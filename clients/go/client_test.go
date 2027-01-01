package openmed_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	openmed "github.com/maziyarpanahi/openmed/clients/go/v5"
)

func ptrFloat(v float64) *float64 { return &v }
func ptrInt(v int) *int           { return &v }
func ptrBool(v bool) *bool        { return &v }

// newServer returns a test server whose handler asserts the request and writes
// the provided response, plus a client pointed at it.
func newServer(t *testing.T, handler http.HandlerFunc) (*openmed.Client, *httptest.Server) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	client, err := openmed.New(srv.URL)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return client, srv
}

func decodeBody(t *testing.T, r *http.Request, out any) {
	t.Helper()
	body, err := io.ReadAll(r.Body)
	if err != nil {
		t.Fatalf("read request body: %v", err)
	}
	if err := json.Unmarshal(body, out); err != nil {
		t.Fatalf("decode request body: %v (%s)", err, body)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (fn roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return fn(req)
}

type countingReadCloser struct {
	remaining int
	read      int
}

func (r *countingReadCloser) Read(p []byte) (int, error) {
	if r.remaining == 0 {
		return 0, io.EOF
	}
	n := len(p)
	if n > r.remaining {
		n = r.remaining
	}
	for i := 0; i < n; i++ {
		p[i] = 'x'
	}
	r.remaining -= n
	r.read += n
	return n, nil
}

func (r *countingReadCloser) Close() error { return nil }

// ---------------------------------------------------------------------------
// Generated operations
// ---------------------------------------------------------------------------

// TestEveryOperationMethodSendsItsRoute calls every generated method once, so
// a method that targets the wrong verb or path fails here.
func TestEveryOperationMethodSendsItsRoute(t *testing.T) {
	ctx := context.Background()
	ref := openmed.GovernedWorkflowReference{SchemaVersion: "openmed.service.workflow_request.v1"}
	tests := []struct {
		method string
		path   string
		call   func(*openmed.Client) error
	}{
		{http.MethodPost, "/analyze", func(c *openmed.Client) error {
			_, err := c.Analyze(ctx, openmed.AnalyzeRequest{Text: "note"})
			return err
		}},
		{http.MethodPost, "/brief", func(c *openmed.Client) error {
			_, err := c.Brief(ctx, openmed.BriefRequest{Text: "note"})
			return err
		}},
		{http.MethodPost, "/cohort/resolve", func(c *openmed.Client) error {
			_, err := c.CohortResolve(ctx, openmed.CohortResolveRequest{RecordsJSONL: "{}"})
			return err
		}},
		{http.MethodPost, "/fhir/smart-backend/ingestions", func(c *openmed.Client) error {
			_, err := c.StartSmartBackendIngestion(ctx, openmed.SMARTBackendIngestionRequest{}, nil)
			return err
		}},
		{http.MethodGet, "/fhir/smart-backend/ingestions/job%2F1", func(c *openmed.Client) error {
			_, err := c.SmartBackendIngestionStatus(ctx, "job/1")
			return err
		}},
		{http.MethodGet, "/fhir/smart-backend/ingestions/job%2F1/summary", func(c *openmed.Client) error {
			_, err := c.SmartBackendIngestionSummary(ctx, "job/1")
			return err
		}},
		{http.MethodPost, "/ground", func(c *openmed.Client) error {
			_, err := c.Ground(ctx, openmed.GroundRequest{})
			return err
		}},
		{http.MethodGet, "/health", func(c *openmed.Client) error {
			_, err := c.Health(ctx)
			return err
		}},
		{http.MethodPost, "/jobs", func(c *openmed.Client) error {
			_, err := c.CreateJob(ctx, openmed.DeidentifyJobRequest{
				Documents: []openmed.DeidentifyJobDocument{{Text: "note"}},
			}, nil)
			return err
		}},
		{http.MethodGet, "/jobs/job%2F1", func(c *openmed.Client) error {
			_, err := c.GetJob(ctx, "job/1")
			return err
		}},
		{http.MethodGet, "/livez", func(c *openmed.Client) error {
			_, err := c.Livez(ctx)
			return err
		}},
		{http.MethodGet, "/models/loaded", func(c *openmed.Client) error {
			_, err := c.LoadedModels(ctx)
			return err
		}},
		{http.MethodPost, "/models/unload", func(c *openmed.Client) error {
			_, err := c.UnloadModels(ctx, openmed.ModelUnloadRequest{All: true})
			return err
		}},
		{http.MethodPost, "/omop/load", func(c *openmed.Client) error {
			_, err := c.OMOPLoad(ctx, openmed.OMOPLoadRequest{RecordsJSONL: "{}"})
			return err
		}},
		{http.MethodPost, "/pii/deidentify", func(c *openmed.Client) error {
			_, err := c.PIIDeidentify(ctx, openmed.PIIDeidentifyRequest{Text: "note"}, nil)
			return err
		}},
		{http.MethodPost, "/pii/deidentify/stream", func(c *openmed.Client) error {
			stream, err := c.PIIDeidentifyStream(ctx, openmed.PIIDeidentifyStreamRequest{Text: "note"})
			if err != nil {
				return err
			}
			return stream.Close()
		}},
		{http.MethodPost, "/pii/extract", func(c *openmed.Client) error {
			_, err := c.PIIExtract(ctx, openmed.PIIExtractRequest{Text: "note"})
			return err
		}},
		{http.MethodPost, "/pii/extract/stream", func(c *openmed.Client) error {
			stream, err := c.PIIExtractStream(ctx, openmed.PIIExtractStreamRequest{Text: "note"})
			if err != nil {
				return err
			}
			return stream.Close()
		}},
		{http.MethodPost, "/privacy-gateway/complete", func(c *openmed.Client) error {
			_, err := c.PrivacyGatewayComplete(ctx, openmed.PrivacyGatewayRequest{Text: "note"})
			return err
		}},
		{http.MethodPost, "/profile", func(c *openmed.Client) error {
			_, err := c.Profile(ctx, openmed.ProfileRequest{RecordsJSONL: "{}"})
			return err
		}},
		{http.MethodGet, "/readyz", func(c *openmed.Client) error {
			_, err := c.Readyz(ctx)
			return err
		}},
		{http.MethodGet, "/v1/capabilities", func(c *openmed.Client) error {
			_, err := c.Capabilities(ctx)
			return err
		}},
		{http.MethodPost, "/v1/decisions", func(c *openmed.Client) error {
			_, err := c.FixedOptionDecision(ctx, openmed.FixedOptionDecisionRequest{InputText: "note"})
			return err
		}},
		{http.MethodGet, "/v1/journey/resources", func(c *openmed.Client) error {
			_, err := c.ListJourneyResources(ctx, openmed.ListJourneyResourcesParams{
				ResourceType: openmed.JourneyResourceKindFact,
			})
			return err
		}},
		{http.MethodPost, "/v1/systemone", func(c *openmed.Client) error {
			_, err := c.PrivateSystemOne(ctx, openmed.SystemOneRequest{})
			return err
		}},
		{http.MethodPost, "/v1/workflows/cancel", func(c *openmed.Client) error {
			_, err := c.WorkflowCancel(ctx, openmed.GovernedWorkflowMutation{})
			return err
		}},
		{http.MethodPost, "/v1/workflows/preflight", func(c *openmed.Client) error {
			_, err := c.WorkflowPreflight(ctx, ref)
			return err
		}},
		{http.MethodPost, "/v1/workflows/preview", func(c *openmed.Client) error {
			_, err := c.WorkflowPreview(ctx, ref)
			return err
		}},
		{http.MethodPost, "/v1/workflows/review-receipts", func(c *openmed.Client) error {
			_, err := c.WorkflowReviewReceipts(ctx, openmed.GovernedWorkflowReview{})
			return err
		}},
		{http.MethodPost, "/v1/workflows/status", func(c *openmed.Client) error {
			_, err := c.WorkflowStatus(ctx, ref)
			return err
		}},
	}

	// One test case per generated method; BaseURL is the only hand-written one.
	if got, want := reflect.TypeOf(&openmed.Client{}).NumMethod()-1, len(tests); got != want {
		t.Fatalf("Client has %d operation methods, the test covers %d", got, want)
	}
	for _, test := range tests {
		t.Run(test.method+" "+test.path, func(t *testing.T) {
			client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if r.Method != test.method || r.URL.EscapedPath() != test.path {
					t.Fatalf("request = %s %s, want %s %s", r.Method, r.URL.EscapedPath(), test.method, test.path)
				}
				hasBody := r.ContentLength > 0
				if hasBody != (test.method == http.MethodPost) {
					t.Fatalf("request body present = %v for %s", hasBody, test.method)
				}
				contentType := "application/json"
				if strings.HasSuffix(test.path, "/stream") {
					contentType = "application/x-ndjson"
				}
				w.Header().Set("Content-Type", contentType)
				_, _ = io.WriteString(w, "{}")
			})
			if err := test.call(client); err != nil {
				t.Fatalf("call failed: %v", err)
			}
		})
	}
}

func TestOpenAPIVersionNamesTheDocument(t *testing.T) {
	if openmed.OpenAPIVersion == "" {
		t.Fatal("OpenAPIVersion is empty")
	}
}

func TestRequestBodiesFollowTheOptionalFieldRules(t *testing.T) {
	var received map[string]any
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		received = nil
		decodeBody(t, r, &received)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{}`)
	})

	strategy := openmed.AggregationStrategySimple
	if _, err := client.Analyze(context.Background(), openmed.AnalyzeRequest{
		Text:                "Synthetic note: started drug-a.",
		ConfidenceThreshold: ptrFloat(0),
		AggregationStrategy: &strategy,
		SentenceDetection:   ptrBool(false),
		KeepAlive:           "5m",
	}); err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	want := map[string]any{
		"text":                 "Synthetic note: started drug-a.",
		"confidence_threshold": float64(0),
		"aggregation_strategy": "simple",
		"sentence_detection":   false,
		"keep_alive":           "5m",
	}
	if !reflect.DeepEqual(received, want) {
		t.Fatalf("request body = %v, want %v", received, want)
	}

	if _, err := client.PIIExtract(context.Background(), openmed.PIIExtractRequest{
		Text: "Synthetic note",
		Lang: openmed.PIILanguageEs,
	}); err != nil {
		t.Fatalf("PIIExtract: %v", err)
	}
	if !reflect.DeepEqual(received, map[string]any{"text": "Synthetic note", "lang": "es"}) {
		t.Fatalf("omitted optional fields were sent: %v", received)
	}
}

func TestOptionalZeroValuesAreSent(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/pii/extract/stream":
			var req openmed.PIIExtractStreamRequest
			decodeBody(t, r, &req)
			if req.TokenizerContextChars == nil || *req.TokenizerContextChars != 0 {
				t.Fatalf("TokenizerContextChars = %v, want explicit zero", req.TokenizerContextChars)
			}
			w.Header().Set("Content-Type", "application/x-ndjson")
			_, _ = io.WriteString(w, "{\"type\":\"done\"}\n")
		case "/jobs":
			var req openmed.DeidentifyJobRequest
			decodeBody(t, r, &req)
			if req.Webhook == nil || req.Webhook.BackoffSeconds == nil || *req.Webhook.BackoffSeconds != 0 {
				t.Fatalf("Webhook = %+v, want an explicit zero-second backoff", req.Webhook)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"job-1","status":"queued"}`)
		default:
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
	})

	stream, err := client.PIIExtractStream(context.Background(), openmed.PIIExtractStreamRequest{
		Text:                  "synthetic note",
		TokenizerContextChars: ptrInt(0),
	})
	if err != nil {
		t.Fatalf("PIIExtractStream: %v", err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close PIIExtractStream: %v", err)
	}
	if _, err := client.CreateJob(context.Background(), openmed.DeidentifyJobRequest{
		Documents: []openmed.DeidentifyJobDocument{{Text: "synthetic note"}},
		Webhook: &openmed.JobWebhookRequest{
			URL:            "https://example.com/callback",
			Secret:         "synthetic-secret",
			BackoffSeconds: ptrFloat(0),
		},
	}, nil); err != nil {
		t.Fatalf("CreateJob: %v", err)
	}
}

func TestCreateJobSupportsFractionalWebhookBackoff(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		var req openmed.DeidentifyJobRequest
		decodeBody(t, r, &req)
		if req.Webhook == nil || req.Webhook.BackoffSeconds == nil || *req.Webhook.BackoffSeconds != 0.25 {
			t.Fatalf("Webhook = %+v, want a 0.25-second backoff", req.Webhook)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"job-1","status":"queued","webhook":{"backoff_seconds":0.25}}`)
	})

	resp, err := client.CreateJob(context.Background(), openmed.DeidentifyJobRequest{
		Documents: []openmed.DeidentifyJobDocument{{Text: "synthetic note"}},
		Webhook: &openmed.JobWebhookRequest{
			URL:            "https://example.com/callback",
			Secret:         "synthetic-secret",
			MaxAttempts:    3,
			BackoffSeconds: ptrFloat(0.25),
		},
	}, nil)
	if err != nil {
		t.Fatalf("CreateJob: %v", err)
	}
	webhook, _ := resp["webhook"].(map[string]any)
	if webhook["backoff_seconds"] != 0.25 {
		t.Fatalf("webhook = %+v, want a 0.25-second backoff", resp["webhook"])
	}
}

func TestIdempotencyKeyHeaderIsSentOnlyWhenSet(t *testing.T) {
	const key = "synthetic-retry-key-0001"
	var received [][]string
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		received = append(received, r.Header.Values("Idempotency-Key"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"job_id":"job-1","status":"running"}`)
	})
	ctx := context.Background()
	body := openmed.SMARTBackendIngestionRequest{OutputDir: "synthetic-out"}

	status, err := client.StartSmartBackendIngestion(ctx, body, &openmed.StartSmartBackendIngestionParams{
		IdempotencyKey: key,
	})
	if err != nil {
		t.Fatalf("StartSmartBackendIngestion: %v", err)
	}
	if status["job_id"] != "job-1" {
		t.Fatalf("job ID = %v", status["job_id"])
	}
	if _, err := client.StartSmartBackendIngestion(ctx, body, nil); err != nil {
		t.Fatalf("StartSmartBackendIngestion without params: %v", err)
	}
	if _, err := client.CreateJob(ctx, openmed.DeidentifyJobRequest{}, &openmed.CreateJobParams{}); err != nil {
		t.Fatalf("CreateJob with an empty key: %v", err)
	}
	if len(received) != 3 || len(received[0]) != 1 || received[0][0] != key ||
		len(received[1]) != 0 || len(received[2]) != 0 {
		t.Fatalf("Idempotency-Key values = %q, want one %q then none", received, key)
	}
}

func TestQueryParametersSendOnlyWhatIsSet(t *testing.T) {
	var queries []string
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		queries = append(queries, r.URL.RawQuery)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"state":"success","resources":[],"schema_version":"1.0.0"}`)
	})
	ctx := context.Background()

	page, err := client.ListJourneyResources(ctx, openmed.ListJourneyResourcesParams{
		ResourceType: openmed.JourneyResourceKindCohort,
		First:        ptrInt(5),
		Fields:       "subject_id,concept",
	})
	if err != nil {
		t.Fatalf("ListJourneyResources: %v", err)
	}
	if page.State != "success" || page.SchemaVersion != "1.0.0" {
		t.Fatalf("page = %+v", page)
	}
	if _, err := client.ListJourneyResources(ctx, openmed.ListJourneyResourcesParams{
		ResourceType: openmed.JourneyResourceKindFact,
	}); err != nil {
		t.Fatalf("ListJourneyResources: %v", err)
	}
	if _, err := client.PIIDeidentify(ctx, openmed.PIIDeidentifyRequest{Text: "note"}, &openmed.PIIDeidentifyParams{
		IncludeReceipt: ptrBool(false),
	}); err != nil {
		t.Fatalf("PIIDeidentify: %v", err)
	}
	want := []string{
		"fields=subject_id%2Cconcept&first=5&resource_type=cohort",
		"resource_type=fact",
		"include_receipt=false",
	}
	if !reflect.DeepEqual(queries, want) {
		t.Fatalf("queries = %q, want %q", queries, want)
	}
}

func TestPIIDeidentifyDecodesTheReceiptAndKeepsUndeclaredFields(t *testing.T) {
	const response = `{
		"deidentified_text": "Synthetic note for [NAME].",
		"num_entities_redacted": 1,
		"receipt": {"schema_version": 1, "receipt_type": "deidentification", "decision": "release",
			"counts": {"NAME": 1}, "count_bands": {}, "digests": {}, "evidence": [], "flags": {},
			"issued_at": null, "labels": {}, "policy": null, "reason_codes": [], "signature": null,
			"source_schema": null}
	}`
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RawQuery != "include_receipt=true" {
			t.Fatalf("query = %q", r.URL.RawQuery)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, response)
	})

	resp, err := client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{
		Text:   "Synthetic note for example-person.",
		Method: openmed.DeidentificationMethodMask,
	}, &openmed.PIIDeidentifyParams{IncludeReceipt: ptrBool(true)})
	if err != nil {
		t.Fatalf("PIIDeidentify: %v", err)
	}
	if resp.Receipt.Decision != "release" || resp.Receipt.Counts["NAME"] != 1 {
		t.Fatalf("receipt = %+v", resp.Receipt)
	}
	if resp.Extra["deidentified_text"] != "Synthetic note for [NAME]." || resp.Extra["num_entities_redacted"] != float64(1) {
		t.Fatalf("undeclared fields = %v", resp.Extra)
	}
	if _, ok := resp.Extra["receipt"]; ok {
		t.Fatal("a declared field was copied into Extra")
	}

	encoded, err := json.Marshal(resp)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var roundTrip, original map[string]any
	_ = json.Unmarshal(encoded, &roundTrip)
	_ = json.Unmarshal([]byte(response), &original)
	if roundTrip["deidentified_text"] != original["deidentified_text"] || roundTrip["receipt"] == nil {
		t.Fatalf("round trip lost fields: %s", encoded)
	}
}

func TestFixedOptionDecisionAcceptsBothBodyShapes(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		decodeBody(t, r, &body)
		w.Header().Set("Content-Type", "application/json")
		if _, ok := body["model"]; ok {
			_, _ = io.WriteString(w, `{"model":"openmed/deterministic-fixed-option","receipt":{"decision":"completed"},"answers":[{"name":"urgent","type":"predicate","value":true}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"schema_version":"2.0.0","state":"success","mode":"fixed_choice","choice":"urgent","autonomous_action":false,"receipt":{"decision":"completed"}}`)
	})
	ctx := context.Background()

	openMed, err := client.FixedOptionDecision(ctx, openmed.FixedOptionDecisionRequest{
		Mode:      "fixed_choice",
		InputText: "Synthetic review priority is urgent.",
		Options:   []string{"urgent", "routine"},
	})
	if err != nil {
		t.Fatalf("FixedOptionDecision (OpenMed shape): %v", err)
	}
	result, err := openMed.AsOpenMedFixedOptionDecisionResult()
	if err != nil || result.State != "success" || result.Choice == nil || *result.Choice != "urgent" || result.AutonomousAction || result.Receipt.Decision != "completed" {
		t.Fatalf("OpenMed result = %+v, err = %v", result, err)
	}

	compatible, err := client.FixedOptionDecision(ctx, openmed.OpenAIDecisionsRequest{
		Model:     "openmed/deterministic-fixed-option",
		Input:     "Synthetic review priority is urgent.",
		Questions: []any{map[string]any{"type": "predicate", "name": "urgent"}},
	})
	if err != nil {
		t.Fatalf("FixedOptionDecision (OpenAI-compatible shape): %v", err)
	}
	answers, err := compatible.AsOpenAICompatibleDecisionsResponse()
	if err != nil || answers.Model != "openmed/deterministic-fixed-option" || len(answers.Answers) != 1 || answers.Receipt.Decision != "completed" {
		t.Fatalf("OpenAI-compatible result = %+v, err = %v", answers, err)
	}
	if raw := compatible.Raw(); !json.Valid(raw) || !strings.Contains(string(raw), `"answers"`) {
		t.Fatalf("Raw = %s", raw)
	}
}

func TestFixedOptionDecisionRejectsANilBody(t *testing.T) {
	called := false
	httpClient := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		called = true
		return nil, errors.New("unexpected request")
	})}
	client, err := openmed.New("https://openmed.invalid", openmed.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := client.FixedOptionDecision(context.Background(), nil); err == nil ||
		!strings.Contains(err.Error(), "request body is required") {
		t.Fatalf("error = %v, want a missing-body error", err)
	}
	if called {
		t.Fatal("a nil body reached the HTTP transport")
	}
}

func TestWorkflowMethodsPostTheReferenceOnceAndDecodeTheView(t *testing.T) {
	state := "sha256:" + strings.Repeat("b", 64)
	key := "req_" + strings.Repeat("2", 32)
	ref := openmed.GovernedWorkflowReference{
		SchemaVersion:       "openmed.service.workflow_request.v1",
		RunID:               "run_" + strings.Repeat("1", 32),
		WorkflowID:          "workflow:test.example/review",
		ActionDigest:        "sha256:" + strings.Repeat("a", 64),
		ExpectedStateDigest: &state,
		RequestID:           &key,
	}
	mutation := openmed.GovernedWorkflowMutation{
		SchemaVersion: ref.SchemaVersion, RunID: ref.RunID, WorkflowID: ref.WorkflowID,
		ActionDigest: ref.ActionDigest, ExpectedStateDigest: state, RequestID: key,
	}
	review := openmed.GovernedWorkflowReview{
		SchemaVersion: ref.SchemaVersion, RunID: ref.RunID, WorkflowID: ref.WorkflowID,
		ActionDigest: ref.ActionDigest, ExpectedStateDigest: state, RequestID: key,
		Receipt: openmed.GovernedWorkflowReviewReceipt{
			SchemaVersion: "openmed.agent.approval_receipt.v2",
			Code:          "approved",
			ActionDigest:  ref.ActionDigest,
			TokenDigest:   "sha256:" + strings.Repeat("c", 64),
		},
	}
	cases := []struct {
		path string
		call func(*openmed.Client) (*openmed.GovernedWorkflowView, error)
	}{
		{"preflight", func(c *openmed.Client) (*openmed.GovernedWorkflowView, error) {
			return c.WorkflowPreflight(context.Background(), ref)
		}},
		{"preview", func(c *openmed.Client) (*openmed.GovernedWorkflowView, error) {
			return c.WorkflowPreview(context.Background(), ref)
		}},
		{"status", func(c *openmed.Client) (*openmed.GovernedWorkflowView, error) {
			return c.WorkflowStatus(context.Background(), ref)
		}},
		{"review-receipts", func(c *openmed.Client) (*openmed.GovernedWorkflowView, error) {
			return c.WorkflowReviewReceipts(context.Background(), review)
		}},
		{"cancel", func(c *openmed.Client) (*openmed.GovernedWorkflowView, error) {
			return c.WorkflowCancel(context.Background(), mutation)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.path, func(t *testing.T) {
			for _, refused := range []bool{false, true} {
				calls := 0
				transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
					calls++
					if req.Method != http.MethodPost || req.URL.Path != "/v1/workflows/"+tc.path || req.URL.RawQuery != "" {
						t.Fatal("unexpected workflow transport target")
					}
					var body map[string]any
					decodeBody(t, req, &body)
					if body["run_id"] != ref.RunID || body["action_digest"] != ref.ActionDigest || body["request_id"] != key {
						t.Fatal("workflow reference changed in transport")
					}
					status := http.StatusOK
					response := `{"schema_version":"openmed.service.workflow_response.v1","committed_effect_count":0,"phase":"awaiting_review","effects":[]}`
					if refused {
						status = http.StatusServiceUnavailable
						response = `{"error":{"code":"workflow_mutation_unknown","message":"Governed workflow request refused.","details":[]}}`
					}
					return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(response))}, nil
				})
				client, err := openmed.New("https://openmed.invalid", openmed.WithHTTPClient(&http.Client{Transport: transport}))
				if err != nil {
					t.Fatal(err)
				}
				view, err := tc.call(client)
				if calls != 1 {
					t.Fatal("workflow transport retried")
				}
				if refused {
					var apiError *openmed.APIError
					if !errors.As(err, &apiError) || apiError.Code() != "workflow_mutation_unknown" {
						t.Fatal("unknown mutation result was concealed")
					}
				} else if err != nil || view.Phase != "awaiting_review" || view.CommittedEffectCount != 0 {
					t.Fatalf("workflow view = %+v, err = %v", view, err)
				}
			}
		})
	}
}

func TestMapAndUntypedResponsesDecode(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/health":
			_, _ = io.WriteString(w, `{"status":"ok","service":"openmed"}`)
		case "/readyz":
			_, _ = io.WriteString(w, `"ready"`)
		case "/models/loaded":
			_, _ = io.WriteString(w, `{"max_resident_models":2,"models":{"pii":{"resident":true}}}`)
		}
	})
	ctx := context.Background()

	health, err := client.Health(ctx)
	if err != nil || health["status"] != "ok" || health["service"] != "openmed" {
		t.Fatalf("Health = %v, err = %v", health, err)
	}
	ready, err := client.Readyz(ctx)
	if err != nil || ready != "ready" {
		t.Fatalf("Readyz = %v, err = %v", ready, err)
	}
	loaded, err := client.LoadedModels(ctx)
	if err != nil || loaded["max_resident_models"] != float64(2) {
		t.Fatalf("LoadedModels = %v, err = %v", loaded, err)
	}
}

func TestDecodeErrorsDoNotRepeatResponseText(t *testing.T) {
	const canary = "synthetic-canary-value"
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/brief":
			_, _ = io.WriteString(w, `{"summary": 7, "digest": "`+canary+`"}`)
		default:
			_, _ = io.WriteString(w, `{"status": `+canary+`}`)
		}
	})
	_, healthErr := client.Health(context.Background())
	_, briefErr := client.Brief(context.Background(), openmed.BriefRequest{Text: canary})
	for _, err := range []error{healthErr, briefErr} {
		if err == nil {
			t.Fatal("malformed response decoded")
		}
		if strings.Contains(err.Error(), canary) || strings.Contains(err.Error(), "synthetic") {
			t.Fatalf("decode error repeated response text: %v", err)
		}
	}
	if !strings.Contains(briefErr.Error(), `"summary"`) {
		t.Fatalf("type error should name the field: %v", briefErr)
	}
}

func TestGetJobEscapesPath(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.EscapedPath() != "/jobs/job%2F1" {
			t.Fatalf("escaped path = %q", r.URL.EscapedPath())
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"job/1","status":"done"}`)
	})

	resp, err := client.GetJob(context.Background(), "job/1")
	if err != nil {
		t.Fatalf("GetJob: %v", err)
	}
	if resp["status"] != "done" {
		t.Fatalf("status = %v, want done", resp["status"])
	}
}

// ---------------------------------------------------------------------------
// NDJSON streams
// ---------------------------------------------------------------------------

func TestPIIExtractStreamYieldsTypedEvents(t *testing.T) {
	const ndjson = "{\"type\":\"emit\",\"entity_id\":\"ent-1\",\"span\":{\"label\":\"NAME\",\"start\":0,\"end\":5}}\n\n{\"type\":\"final\",\"audit\":{\"type\":\"final\"}}\n"
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if accept := r.Header.Get("Accept"); accept != "application/x-ndjson" {
			t.Fatalf("Accept = %q, want application/x-ndjson", accept)
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, ndjson)
	})

	stream, err := client.PIIExtractStream(context.Background(), openmed.PIIExtractStreamRequest{
		Text:      "synthetic note",
		ChunkSize: 512,
	})
	if err != nil {
		t.Fatalf("PIIExtractStream: %v", err)
	}
	defer stream.Close()

	if !stream.Next() {
		t.Fatalf("first Next = false: %v", stream.Err())
	}
	var emit struct {
		EntityID string `json:"entity_id"`
		Span     struct {
			Label string `json:"label"`
			End   int    `json:"end"`
		} `json:"span"`
	}
	if event := stream.Event(); event.Type != "emit" || event.Decode(&emit) != nil ||
		emit.EntityID != "ent-1" || emit.Span.Label != "NAME" || emit.Span.End != 5 {
		t.Fatalf("unexpected first event: %+v (%+v)", stream.Event(), emit)
	}
	if !stream.Next() || stream.Event().Type != "final" {
		t.Fatalf("unexpected final event: %+v, err=%v", stream.Event(), stream.Err())
	}
	if stream.Next() {
		t.Fatal("unexpected third stream event")
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}
}

func TestPIIDeidentifyStreamSendsTheBody(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		var req openmed.PIIDeidentifyStreamRequest
		decodeBody(t, r, &req)
		if req.ChunkSize != 512 || req.Method != openmed.DeidentificationMethodMask || !req.KeepMapping {
			t.Fatalf("request = %+v", req)
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, "{\"type\":\"chunk\",\"index\":0,\"redacted_text\":\"Synthetic [NAME]\"}\n")
	})

	stream, err := client.PIIDeidentifyStream(context.Background(), openmed.PIIDeidentifyStreamRequest{
		Text:        "Synthetic example-person",
		Method:      openmed.DeidentificationMethodMask,
		KeepMapping: true,
		ChunkSize:   512,
	})
	if err != nil {
		t.Fatalf("PIIDeidentifyStream: %v", err)
	}
	defer stream.Close()
	var chunk openmed.JSONObject
	if !stream.Next() || stream.Event().Decode(&chunk) != nil || chunk["redacted_text"] != "Synthetic [NAME]" {
		t.Fatalf("chunk = %v, err = %v", chunk, stream.Err())
	}
}

func TestStreamReturnsBeforeResponseCompletes(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, "{\"type\":\"emit\"}\n")
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Error("test response writer does not support flushing")
			return
		}
		flusher.Flush()
		<-release
		_, _ = io.WriteString(w, "{\"type\":\"final\"}\n")
	}))
	defer func() {
		select {
		case <-release:
		default:
			close(release)
		}
		srv.Close()
	}()

	client, err := openmed.New(srv.URL)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	type result struct {
		stream *openmed.EventStream
		err    error
	}
	resultCh := make(chan result, 1)
	go func() {
		stream, streamErr := client.PIIExtractStream(
			context.Background(),
			openmed.PIIExtractStreamRequest{Text: "synthetic note"},
		)
		resultCh <- result{stream: stream, err: streamErr}
	}()

	var got result
	select {
	case got = <-resultCh:
	case <-time.After(5 * time.Second):
		t.Fatal("PIIExtractStream waited for the response to finish")
	}
	if got.err != nil {
		t.Fatalf("PIIExtractStream: %v", got.err)
	}
	defer got.stream.Close()
	if !got.stream.Next() || got.stream.Event().Type != "emit" {
		t.Fatalf("first event = %+v, err=%v", got.stream.Event(), got.stream.Err())
	}
	close(release)
}

func TestStreamBoundsEachEvent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, "{\"type\":\"emit\",\"audit\":{\"padding\":\"")
		_, _ = io.WriteString(w, strings.Repeat("x", 1024))
		_, _ = io.WriteString(w, "\"}}\n")
	}))
	defer srv.Close()
	client, err := openmed.New(srv.URL, openmed.WithMaxStreamEventBytes(128))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	stream, err := client.PIIExtractStream(
		context.Background(),
		openmed.PIIExtractStreamRequest{Text: "synthetic note"},
	)
	if err != nil {
		t.Fatalf("PIIExtractStream: %v", err)
	}
	defer stream.Close()
	if stream.Next() {
		t.Fatal("oversized event unexpectedly decoded")
	}
	if stream.Err() == nil || strings.Contains(stream.Err().Error(), "xxxx") {
		t.Fatalf("oversized event error = %v", stream.Err())
	}
}

func TestStreamRejectsNonNDJSONSuccess(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"error":{"code":"proxy_error"}}`)
	})

	stream, err := client.PIIExtractStream(
		context.Background(),
		openmed.PIIExtractStreamRequest{Text: "synthetic note"},
	)
	if err == nil || !strings.Contains(err.Error(), "non-NDJSON") {
		t.Fatalf("PIIExtractStream error = %v, want a non-NDJSON error", err)
	}
	if stream != nil {
		t.Fatal("non-NDJSON response returned a stream")
	}
}

func TestStreamMapsErrorResponses(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"code":"rate_limited","message":"Slow down."}}`)
	})
	_, err := client.PIIDeidentifyStream(context.Background(), openmed.PIIDeidentifyStreamRequest{Text: "note"})
	apiErr, ok := openmed.AsAPIError(err)
	if !ok || apiErr.StatusCode != http.StatusTooManyRequests || apiErr.Code() != "rate_limited" {
		t.Fatalf("error = %v, want a 429 rate_limited APIError", err)
	}
}

func TestStreamRejectsMalformedEventsWithoutRepeatingThem(t *testing.T) {
	const canary = "synthetic-upstream-body"
	tests := []struct {
		line string
		want string
	}{
		{"null", "not a JSON object"},
		{`{"error":{"message":"` + canary + `"}}`, "has no type"},
		{`{"type":7,"note":"` + canary + `"}`, "has no type"},
		{`{"type":"emit","note":"` + canary, "invalid JSON"},
	}
	for _, test := range tests {
		t.Run(test.want, func(t *testing.T) {
			client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/x-ndjson; charset=utf-8")
				_, _ = io.WriteString(w, test.line+"\n")
			})
			stream, err := client.PIIExtractStream(
				context.Background(),
				openmed.PIIExtractStreamRequest{Text: "synthetic note"},
			)
			if err != nil {
				t.Fatalf("PIIExtractStream: %v", err)
			}
			defer stream.Close()
			if stream.Next() {
				t.Fatal("malformed event unexpectedly decoded")
			}
			err = stream.Err()
			if err == nil || !strings.Contains(err.Error(), test.want) || strings.Contains(err.Error(), canary) {
				t.Fatalf("stream error = %v, want %q without the event text", err, test.want)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Transport, base URL and error envelope
// ---------------------------------------------------------------------------

func TestNewNormalizesBaseURL(t *testing.T) {
	client, err := openmed.New("https://example.com:8080///")
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if got := client.BaseURL(); got != "https://example.com:8080" {
		t.Fatalf("BaseURL = %q, want trailing slashes trimmed", got)
	}
}

func TestNewRejectsInvalidBaseURL(t *testing.T) {
	if _, err := openmed.New("://not-a-url"); err == nil {
		t.Fatal("expected an error for an invalid base URL")
	}
}

func TestNewRejectsNonHTTPBaseURLs(t *testing.T) {
	for _, baseURL := range []string{
		"localhost:8080",
		"/relative",
		"ftp://example.com",
		"http:///missing-host",
		"http://:8080",
		"http://user:secret@example.com",
		"http://example.com/api/../v1",
		"http://example.com/api/%2e%2e/v1",
		"http://example.com?token=secret",
		"http://example.com#fragment",
	} {
		t.Run(baseURL, func(t *testing.T) {
			if _, err := openmed.New(baseURL); err == nil {
				t.Fatalf("New(%q) succeeded, want an error", baseURL)
			}
		})
	}
}

func TestNewRequiresHTTPSForNonLoopbackHosts(t *testing.T) {
	for _, baseURL := range []string{
		"http://example.com:8080",
		"http://openmed.internal:8080",
		"http://0.0.0.0:8080",
		"http://[::]:8080",
	} {
		t.Run(baseURL, func(t *testing.T) {
			if _, err := openmed.New(baseURL); err == nil {
				t.Fatalf("New(%q) succeeded without an insecure-HTTP opt-in", baseURL)
			}
		})
	}

	for _, baseURL := range []string{
		"http://localhost:8080",
		"http://LOCALHOST.:8080",
		"http://127.0.0.1:8080",
		"http://127.42.0.1:8080",
		"http://[::1]:8080",
	} {
		t.Run(baseURL, func(t *testing.T) {
			if _, err := openmed.New(baseURL); err != nil {
				t.Fatalf("New(%q): %v", baseURL, err)
			}
		})
	}

	client, err := openmed.New(
		"http://openmed.internal:8080",
		openmed.WithInsecureHTTP(),
	)
	if err != nil {
		t.Fatalf("New with explicit insecure HTTP: %v", err)
	}
	if got := client.BaseURL(); got != "http://openmed.internal:8080" {
		t.Fatalf("BaseURL = %q", got)
	}
}

func TestNewValidationErrorsDoNotExposeBaseURLSecrets(t *testing.T) {
	tests := []struct {
		baseURL string
		secret  string
	}{
		{"http://user:synthetic-password@example.com", "synthetic-password"},
		{"http://example.com?token=synthetic-query-token", "synthetic-query-token"},
		{"://synthetic-malformed-secret", "synthetic-malformed-secret"},
		{"http://example.com/synthetic-path-secret", "synthetic-path-secret"},
	}
	for _, test := range tests {
		_, err := openmed.New(test.baseURL)
		if err == nil {
			t.Fatalf("New(%q) unexpectedly succeeded", test.baseURL)
		}
		if strings.Contains(err.Error(), test.secret) {
			t.Fatalf("validation error exposed secret %q: %v", test.secret, err)
		}
	}
}

func TestNewPreservesBasePath(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/openmed/health" {
			t.Fatalf("path = %q, want /openmed/health", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"status":"ok","service":"openmed"}`)
	})

	client, err := openmed.New(client.BaseURL() + "/openmed/")
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := client.Health(context.Background()); err != nil {
		t.Fatalf("Health: %v", err)
	}
}

func TestDefaultClientDoesNotForwardClinicalTextAcrossRedirects(t *testing.T) {
	redirectTargetCalled := false
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirectTargetCalled = true
		w.WriteHeader(http.StatusOK)
	}))
	defer target.Close()

	redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer redirector.Close()
	client, err := openmed.New(redirector.URL)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{
		Text: "synthetic note for patient example-0000, record 0000",
	}, nil)
	apiErr, ok := openmed.AsAPIError(err)
	if !ok || apiErr.StatusCode != http.StatusTemporaryRedirect {
		t.Fatalf("PIIDeidentify error = %v, want a 307 APIError", err)
	}
	if redirectTargetCalled {
		t.Fatal("default client forwarded clinical text to a redirect target")
	}
}

func TestCustomClientWithoutPolicyDoesNotForwardClinicalTextAcrossRedirects(t *testing.T) {
	redirectTargetCalled := false
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirectTargetCalled = true
		w.WriteHeader(http.StatusOK)
	}))
	defer target.Close()

	redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer redirector.Close()

	httpClient := &http.Client{Timeout: time.Second}
	client, err := openmed.New(
		redirector.URL,
		openmed.WithHTTPClient(httpClient),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{
		Text: "synthetic note for patient example-0000, record 0000",
	}, nil)
	apiErr, ok := openmed.AsAPIError(err)
	if !ok || apiErr.StatusCode != http.StatusTemporaryRedirect {
		t.Fatalf("PIIDeidentify error = %v, want a 307 APIError", err)
	}
	if redirectTargetCalled {
		t.Fatal("custom client with a nil policy forwarded clinical text")
	}
	if httpClient.CheckRedirect != nil {
		t.Fatal("WithHTTPClient mutated the caller's client")
	}
}

func TestCustomClientPreservesExplicitRedirectPolicy(t *testing.T) {
	policyCalled := false
	redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/elsewhere", http.StatusTemporaryRedirect)
	}))
	defer redirector.Close()

	httpClient := &http.Client{
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			policyCalled = true
			return http.ErrUseLastResponse
		},
	}
	client, err := openmed.New(redirector.URL, openmed.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = client.Health(context.Background())
	apiErr, ok := openmed.AsAPIError(err)
	if !ok || apiErr.StatusCode != http.StatusTemporaryRedirect {
		t.Fatalf("Health error = %v, want a 307 APIError", err)
	}
	if !policyCalled {
		t.Fatal("explicit redirect policy was not used")
	}
}

func TestWithHTTPClient(t *testing.T) {
	called := false
	httpClient := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		called = true
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(`{"status":"ok","service":"openmed"}`)),
			Request:    req,
		}, nil
	})}
	client, err := openmed.New("https://openmed.invalid", openmed.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := client.Health(context.Background()); err != nil {
		t.Fatalf("Health: %v", err)
	}
	if !called {
		t.Fatal("custom HTTP client was not used")
	}
}

func TestTransportErrorsDoNotExposeBasePathsOrJobIDs(t *testing.T) {
	httpClient := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return nil, errors.New("synthetic dial failure")
	})}
	client, err := openmed.New(
		"https://openmed.invalid/synthetic-base-secret",
		openmed.WithHTTPClient(httpClient),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = client.GetJob(context.Background(), "synthetic-patient-job-id")
	if err == nil {
		t.Fatal("GetJob unexpectedly succeeded")
	}
	for _, secret := range []string{"synthetic-base-secret", "synthetic-patient-job-id"} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("transport error exposed %q: %v", secret, err)
		}
	}
}

func TestAPIErrorEnvelope(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnprocessableEntity)
		_, _ = io.WriteString(w, `{"error":{"code":"validation_error","message":"Text must not be blank","details":[{"field":"text","message":"blank"}],"request_id":"req-1"}}`)
	})

	_, err := client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{Text: "   "}, nil)
	if err == nil {
		t.Fatal("expected an error")
	}
	apiErr, ok := openmed.AsAPIError(err)
	if !ok {
		t.Fatalf("expected *APIError, got %T", err)
	}
	if apiErr.StatusCode != http.StatusUnprocessableEntity {
		t.Fatalf("StatusCode = %d, want 422", apiErr.StatusCode)
	}
	if apiErr.Code() != "validation_error" {
		t.Fatalf("Code = %q, want validation_error", apiErr.Code())
	}
	if apiErr.Envelope.Error.Message != "Text must not be blank" {
		t.Fatalf("Message = %q", apiErr.Envelope.Error.Message)
	}
	if apiErr.Details() == nil {
		t.Fatal("Details should be populated")
	}
	if apiErr.Envelope.Error.RequestID != "req-1" {
		t.Fatalf("RequestID = %q, want req-1", apiErr.Envelope.Error.RequestID)
	}
	if got := apiErr.Error(); !strings.Contains(got, "422") ||
		strings.Contains(got, "validation_error") ||
		strings.Contains(got, "Text must not be blank") {
		t.Fatalf("Error() = %q, want a PHI-safe status-only summary", got)
	}
}

func TestAPIErrorDefaultStringOmitsEnvelopeMessageAndDetails(t *testing.T) {
	const sensitive = "synthetic patient example-0000, record 0000"
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnprocessableEntity)
		_, _ = io.WriteString(w, `{"error":{"code":"validation_error","message":"`+sensitive+`","details":"`+sensitive+`"}}`)
	})

	_, err := client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{
		Text: "synthetic note",
	}, nil)
	apiErr, ok := openmed.AsAPIError(err)
	if !ok {
		t.Fatalf("expected *APIError, got %T", err)
	}
	if apiErr.Envelope.Error.Message != sensitive || apiErr.Details() != sensitive {
		t.Fatal("typed APIError did not preserve the explicit service envelope")
	}
	if strings.Contains(apiErr.Error(), sensitive) {
		t.Fatal("default APIError string exposed service message or details")
	}
}

func TestAPIErrorNonEnvelopeFallback(t *testing.T) {
	const sensitiveBody = "upstream rendered patient: example-0000, record 0000"
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
		_, _ = io.WriteString(w, sensitiveBody)
	})

	_, err := client.Health(context.Background())
	apiErr, ok := openmed.AsAPIError(err)
	if !ok {
		t.Fatalf("expected *APIError, got %T", err)
	}
	if apiErr.StatusCode != http.StatusBadGateway {
		t.Fatalf("StatusCode = %d, want 502", apiErr.StatusCode)
	}
	if apiErr.Code() != "http_error" {
		t.Fatalf("Code = %q, want http_error", apiErr.Code())
	}
	if apiErr.Details() != nil {
		t.Fatalf("Details = %#v, want fail-closed nil", apiErr.Details())
	}
	encoded, marshalErr := json.Marshal(apiErr.Envelope)
	if marshalErr != nil {
		t.Fatalf("marshal fallback envelope: %v", marshalErr)
	}
	if strings.Contains(apiErr.Error(), sensitiveBody) || strings.Contains(string(encoded), sensitiveBody) {
		t.Fatal("malformed upstream body was retained in APIError")
	}
}

func TestAPIErrorRejectsUntrustedOrMalformedEnvelopes(t *testing.T) {
	const sensitive = "example-0000, record 0000"
	tests := []struct {
		name        string
		contentType string
		body        string
	}{
		{
			name:        "wrong content type",
			contentType: "text/plain",
			body:        `{"error":{"code":"proxy_error","message":"` + sensitive + `","details":"` + sensitive + `"}}`,
		},
		{
			name:        "missing message",
			contentType: "application/json",
			body:        `{"error":{"code":"proxy_error","details":"` + sensitive + `"}}`,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", test.contentType)
				w.WriteHeader(http.StatusBadGateway)
				_, _ = io.WriteString(w, test.body)
			})
			_, err := client.Health(context.Background())
			apiErr, ok := openmed.AsAPIError(err)
			if !ok {
				t.Fatalf("expected *APIError, got %T", err)
			}
			encoded, marshalErr := json.Marshal(apiErr.Envelope)
			if marshalErr != nil {
				t.Fatalf("marshal fallback envelope: %v", marshalErr)
			}
			if apiErr.Details() != nil || strings.Contains(string(encoded), sensitive) {
				t.Fatalf("untrusted error body was retained: %s", encoded)
			}
		})
	}
}

func TestAPIErrorFallbackReadsMalformedBodyWithBound(t *testing.T) {
	body := &countingReadCloser{remaining: 4 << 20}
	httpClient := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusBadGateway,
			Header:     make(http.Header),
			Body:       body,
			Request:    req,
		}, nil
	})}
	client, err := openmed.New("https://openmed.invalid", openmed.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = client.Health(context.Background())
	apiErr, ok := openmed.AsAPIError(err)
	if !ok {
		t.Fatalf("expected *APIError, got %T", err)
	}
	if apiErr.Details() != nil {
		t.Fatalf("Details = %#v, want fail-closed nil", apiErr.Details())
	}
	if body.read >= 4<<20 {
		t.Fatalf("client read an unbounded error body: %d bytes", body.read)
	}
}

func TestBufferedResponseBodyIsBounded(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, strings.Repeat("x", 1024))
	})
	limited, err := openmed.New(client.BaseURL(), openmed.WithMaxResponseBodyBytes(128))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := limited.Health(context.Background()); !errors.Is(err, openmed.ErrResponseTooLarge) {
		t.Fatalf("Health error = %v, want ErrResponseTooLarge", err)
	}
}

func TestMaximumResponseLimitDoesNotOverflow(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"status":"ok","service":"openmed"}`)
	})
	unbounded, err := openmed.New(
		client.BaseURL(),
		openmed.WithMaxResponseBodyBytes(math.MaxInt64),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	response, err := unbounded.Health(context.Background())
	if err != nil {
		t.Fatalf("Health: %v", err)
	}
	if response["status"] != "ok" {
		t.Fatalf("Health status = %q, want ok", response["status"])
	}
}

func TestTypedResponsesRequireJSONObject(t *testing.T) {
	for _, body := range []string{"", "null", "[]", `"ok"`} {
		t.Run(body, func(t *testing.T) {
			client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, body)
			})
			response, err := client.Health(context.Background())
			if err == nil || !strings.Contains(err.Error(), "not a JSON object") {
				t.Fatalf("Health error = %v, want a JSON-object error", err)
			}
			if response != nil {
				t.Fatalf("Health response = %+v, want nil", response)
			}
		})
	}
}

func TestContextCancellation(t *testing.T) {
	client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"status":"ok","service":"openmed","version":"1.0.0","profile":"default"}`)
	})

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := client.Health(ctx); err == nil {
		t.Fatal("expected a context cancellation error")
	}
}

func TestJobMethodsRejectAmbiguousPathSegments(t *testing.T) {
	called := false
	httpClient := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		called = true
		return nil, errors.New("unexpected request")
	})}
	client, err := openmed.New("https://openmed.invalid", openmed.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	calls := []struct {
		name string
		call func(string) error
	}{
		{"GetJob", func(id string) error { _, err := client.GetJob(context.Background(), id); return err }},
		{"SmartBackendIngestionStatus", func(id string) error {
			_, err := client.SmartBackendIngestionStatus(context.Background(), id)
			return err
		}},
		{"SmartBackendIngestionSummary", func(id string) error {
			_, err := client.SmartBackendIngestionSummary(context.Background(), id)
			return err
		}},
	}
	for _, call := range calls {
		for _, jobID := range []string{"", "   ", ".", ".."} {
			t.Run(call.name+"/"+jobID, func(t *testing.T) {
				if err := call.call(jobID); err == nil {
					t.Fatalf("job ID %q unexpectedly succeeded", jobID)
				}
			})
		}
	}
	if called {
		t.Fatal("invalid job ID reached the HTTP transport")
	}
}
