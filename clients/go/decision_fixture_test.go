package openmed_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	openmed "github.com/maziyarpanahi/openmed/clients/go/v5"
)

// decisionFixtureCase is one exchange of the shared POST /v1/decisions
// fixture that the Python, TypeScript and Go clients replay.
type decisionFixtureCase struct {
	Name     string          `json:"name"`
	Shape    *string         `json:"shape"`
	Typed    bool            `json:"typed"`
	Request  json.RawMessage `json:"request"`
	Status   int             `json:"status"`
	Response json.RawMessage `json:"response"`
	Error    *struct {
		Code    string `json:"code"`
		Details any    `json:"details"`
	} `json:"error"`
}

func loadDecisionFixture(t *testing.T) []decisionFixtureCase {
	t.Helper()
	path := filepath.Join("..", "..", "tests", "fixtures", "service", "decision-negotiation-v1.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read shared decision fixture: %v", err)
	}
	var document struct {
		Cases []decisionFixtureCase `json:"cases"`
	}
	if err := json.Unmarshal(data, &document); err != nil {
		t.Fatalf("decode shared decision fixture: %v", err)
	}
	return document.Cases
}

func decodeJSON(t *testing.T, data []byte) any {
	t.Helper()
	var value any
	if err := json.Unmarshal(data, &value); err != nil {
		t.Fatalf("decode JSON: %v", err)
	}
	return value
}

func TestDecisionNegotiationFixturesRoundTrip(t *testing.T) {
	ran := 0
	for _, tc := range loadDecisionFixture(t) {
		if !tc.Typed || tc.Shape == nil {
			continue
		}
		ran++
		tc := tc
		t.Run(tc.Name, func(t *testing.T) {
			var sent []byte
			client, _ := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/v1/decisions" {
					t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
				}
				sent, _ = io.ReadAll(r.Body)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.Status)
				if tc.Status == http.StatusOK {
					_, _ = w.Write(tc.Response)
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{
					"code":    tc.Error.Code,
					"message": "Synthetic refusal",
					"details": tc.Error.Details,
				}})
			})
			ctx := context.Background()
			var body openmed.FixedOptionDecisionBody
			switch *tc.Shape {
			case "openmed":
				var req openmed.FixedOptionDecisionRequest
				if decodeErr := json.Unmarshal(tc.Request, &req); decodeErr != nil {
					t.Fatalf("typed request: %v", decodeErr)
				}
				body = req
			case "openai_decisions":
				var req openmed.OpenAIDecisionsRequest
				if decodeErr := json.Unmarshal(tc.Request, &req); decodeErr != nil {
					t.Fatalf("typed request: %v", decodeErr)
				}
				body = req
			default:
				t.Fatalf("unknown shape %q", *tc.Shape)
			}
			response, err := client.FixedOptionDecision(ctx, body, nil)
			if err == nil {
				want := decodeJSON(t, tc.Response).(map[string]any)
				if !reflect.DeepEqual(decodeJSON(t, response.Raw()), any(want)) {
					t.Fatal("response body changed in transport")
				}
				switch *tc.Shape {
				case "openmed":
					got, decodeErr := response.AsOpenMedFixedOptionDecisionResult()
					if decodeErr != nil {
						t.Fatalf("decode OpenMed result: %v", decodeErr)
					}
					if got.State != want["state"] || got.SchemaVersion != want["schema_version"] {
						t.Fatalf("result state/version = %s/%s", got.State, got.SchemaVersion)
					}
					if got.AutonomousAction || got.Advisory != want["advisory"] {
						t.Fatal("review-only provenance was not preserved")
					}
					questions, _ := want["questions"].([]any)
					if len(got.Questions) != len(questions) {
						t.Fatalf("questions = %d, want %d", len(got.Questions), len(questions))
					}
				case "openai_decisions":
					got, decodeErr := response.AsOpenAICompatibleDecisionsResponse()
					if decodeErr != nil {
						t.Fatalf("decode OpenAI-compatible result: %v", decodeErr)
					}
					answers := want["answers"].([]any)
					if got.Model != want["model"] || !reflect.DeepEqual(got.Answers, answers) {
						t.Fatalf("model/answers = %s/%v", got.Model, got.Answers)
					}
					review := want["openmed"].(map[string]any)
					if got.Openmed == nil || got.Openmed.State != review["state"] ||
						got.Openmed.AutonomousAction || got.Openmed.Advisory != review["advisory"] {
						t.Fatal("openmed review envelope was not preserved")
					}
				}
			}
			if !reflect.DeepEqual(decodeJSON(t, sent), decodeJSON(t, tc.Request)) {
				t.Fatalf("wire body differs from the shared fixture: %s", sent)
			}
			if tc.Status == http.StatusOK {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			apiErr, ok := openmed.AsAPIError(err)
			if !ok || apiErr.StatusCode != tc.Status || apiErr.Code() != tc.Error.Code {
				t.Fatalf("error = %v, want %d %s", err, tc.Status, tc.Error.Code)
			}
		})
	}
	if ran < 4 {
		t.Fatalf("only %d typed fixture cases ran", ran)
	}
}
