# OpenMed Go REST Client

Dependency-light Go client for the OpenMed REST service. It is built entirely on
the standard library (`net/http`) with **no third-party dependencies**.

The client is generated from the service's OpenAPI document,
`docs/api/openapi.json`, by `scripts/generate_rest_clients.py`. Every OpenAPI
operation has exactly one method on `Client`, and every component schema has one
type, in `client_gen.go`. The hand-written `transport.go` holds the runtime the
generated methods share: base-URL validation, the redirect policy, bounded
reads, the typed `*APIError` and the NDJSON event reader. Upgrading from the 4.x
client: see
[Generated clients](https://github.com/maziyarpanahi/openmed/blob/master/docs/migration/4.3-to-5.0.md#generated-clients-go)
for the call mapping.

- One method per operation, one type per schema, and enum-like string
  constants for the de-identification method, PII language, aggregation
  strategy and Journey resource kind.
- A configurable base URL and injectable `*http.Client`.
- A `context.Context` on every call for cancellation and deadlines.
- Non-2xx responses surfaced as a typed `*APIError` carrying the service error
  envelope (`code`, `message`, `details`, `request_id`).
- Bounded buffered responses, bounded stream events, redirects disabled by
  default, and HTTPS required for non-loopback hosts so clinical text and
  service credentials are not silently exposed in transit.

## Install

The module versions in lockstep with OpenMed. Its tags are
`clients/go/vX.Y.Z` (for example `clients/go/v5.0.0` for OpenMed 5.0.0), and
because the major version is 5 the module path ends in `/v5`:

```bash
go get github.com/maziyarpanahi/openmed/clients/go/v5@latest
```

Import it as `openmed`:

```go
import openmed "github.com/maziyarpanahi/openmed/clients/go/v5"
```

A breaking change to the generated surface ships with an OpenMed major release,
which moves the module to the next `/vN` path. The 4.x client was never tagged;
code that imported `github.com/maziyarpanahi/openmed/clients/go` at a commit
keeps building against that commit.

## Methods

Method names come from the OpenAPI operation ids: the route suffix that FastAPI
appends and a trailing `_route` are dropped, and the rest is PascalCased with
common initialisms (`PII`, `OMOP`, `ID`, `URL`, ...). Arguments follow one
order: `ctx`, path parameters as strings, the request body, then a `*<Method>Params`
struct with the query and header parameters (`nil` sends none; a struct is
passed by value when it holds a required parameter).

| Method | Route |
| --- | --- |
| `Analyze(ctx, body)` | `POST /analyze` |
| `Brief(ctx, body)` | `POST /brief` |
| `CohortResolve(ctx, body)` | `POST /cohort/resolve` |
| `StartSmartBackendIngestion(ctx, body, params)` | `POST /fhir/smart-backend/ingestions` |
| `SmartBackendIngestionStatus(ctx, jobID)` | `GET /fhir/smart-backend/ingestions/{job_id}` |
| `SmartBackendIngestionSummary(ctx, jobID)` | `GET /fhir/smart-backend/ingestions/{job_id}/summary` |
| `Ground(ctx, body)` | `POST /ground` |
| `Health(ctx)` | `GET /health` |
| `CreateJob(ctx, body, params)` | `POST /jobs` |
| `GetJob(ctx, jobID)` | `GET /jobs/{job_id}` |
| `Livez(ctx)` | `GET /livez` |
| `LoadedModels(ctx)` | `GET /models/loaded` |
| `UnloadModels(ctx, body)` | `POST /models/unload` |
| `OMOPLoad(ctx, body)` | `POST /omop/load` |
| `PIIDeidentify(ctx, body, params)` | `POST /pii/deidentify` |
| `PIIDeidentifyStream(ctx, body)` | `POST /pii/deidentify/stream` |
| `PIIExtract(ctx, body)` | `POST /pii/extract` |
| `PIIExtractStream(ctx, body)` | `POST /pii/extract/stream` |
| `PrivacyGatewayComplete(ctx, body)` | `POST /privacy-gateway/complete` |
| `Profile(ctx, body)` | `POST /profile` |
| `Readyz(ctx)` | `GET /readyz` |
| `Capabilities(ctx)` | `GET /v1/capabilities` |
| `FixedOptionDecision(ctx, body, params)` | `POST /v1/decisions` |
| `ListJourneyResources(ctx, params)` | `GET /v1/journey/resources` |
| `PrivateSystemOne(ctx, body)` | `POST /v1/systemone` |
| `WorkflowCancel(ctx, body)` | `POST /v1/workflows/cancel` |
| `WorkflowPreflight(ctx, body)` | `POST /v1/workflows/preflight` |
| `WorkflowPreview(ctx, body)` | `POST /v1/workflows/preview` |
| `WorkflowReviewReceipts(ctx, body)` | `POST /v1/workflows/review-receipts` |
| `WorkflowStatus(ctx, body)` | `POST /v1/workflows/status` |

Response types are exactly what the OpenAPI document declares. Where it declares
a free-form JSON object (for example `Analyze`, `PIIExtract`, `GetJob`), the
method returns a `JSONObject` (`map[string]any`, numbers as `float64`).
`PIIDeidentifyResponse` types the optional `receipt` member and keeps the other
members in `Extra`. `FixedOptionDecision` takes either request shape (both
implement `FixedOptionDecisionBody`) and returns a `FixedOptionDecisionResponse`
that you decode with the `As...` method for the shape you sent.

Request fields follow fixed rules so that "omitted" and "zero" stay distinct
where the service treats them differently: required fields are plain values
without `omitempty`; optional fields carry `omitempty`; an optional boolean is a
`*bool` unless its default is `false`; an optional number is a pointer unless
its default is zero or zero is out of range; nullable fields and optional
nested objects are pointers. Each optional field documents its server default.

Workflow methods (`WorkflowPreflight`, `WorkflowPreview`, `WorkflowStatus`,
`WorkflowReviewReceipts`, `WorkflowCancel`) send the reference once and return
the metadata-only `GovernedWorkflowView`. They do not verify a receipt, grant
reviewer authority, poll or retry. The server's explicitly enabled custody
service owns authority, state comparisons and durable idempotency. Cancellation
records intent; a transport failure may leave the commit result unknown.

## Usage

```go
package main

import (
	"context"
	"fmt"
	"log"

	openmed "github.com/maziyarpanahi/openmed/clients/go/v5"
)

func main() {
	client, err := openmed.New("http://localhost:8080")
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()

	// Liveness / readiness.
	health, err := client.Health(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("service:", health["service"], "status:", health["status"])

	// Analyze clinical text.
	strategy := openmed.AggregationStrategySimple
	confidence := 0.25
	analysis, err := client.Analyze(ctx, openmed.AnalyzeRequest{
		Text:                "Synthetic note: patient started drug-a for condition-b.",
		ModelName:           "disease_detection_superclinical",
		ConfidenceThreshold: &confidence,
		AggregationStrategy: &strategy,
		KeepAlive:           "5m",
	})
	if err != nil {
		log.Fatal(err)
	}
	entities, _ := analysis["entities"].([]any)
	fmt.Println("entities:", len(entities))

	// De-identify and ask for the policy receipt.
	includeReceipt := true
	deid, err := client.PIIDeidentify(ctx, openmed.PIIDeidentifyRequest{
		Text:   "Synthetic note for example-person, record 0000.",
		Method: openmed.DeidentificationMethodMask,
		Lang:   openmed.PIILanguageEn,
	}, &openmed.PIIDeidentifyParams{IncludeReceipt: &includeReceipt})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(deid.Extra["deidentified_text"])
	if deid.Receipt != nil {
		fmt.Println("receipt decision:", deid.Receipt.Decision)
	}

	// Read one bounded, minimum-necessary Journey resource page.
	first := 20
	facts, err := client.ListJourneyResources(ctx, openmed.ListJourneyResourcesParams{
		ResourceType: openmed.JourneyResourceKindFact,
		Purpose:      "care_review",
		First:        &first,
		Fields:       "subject_id,concept,assertion",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("journey state:", facts.State, "facts:", len(facts.Resources))

	// Evaluate a bounded fixed-option decision. Non-success states remain typed.
	response, err := client.FixedOptionDecision(ctx, openmed.FixedOptionDecisionRequest{
		Mode:      "fixed_choice",
		InputText: "Synthetic review priority is urgent.",
		Options:   []string{"urgent", "routine"},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	decision, err := response.AsOpenMedFixedOptionDecisionResult()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("decision state:", decision.State)

	// The same route accepts an OpenAI-compatible Decisions body and answers
	// in that shape. Model must name the model the service decides with.
	response, err = client.FixedOptionDecision(ctx, openmed.OpenAIDecisionsRequest{
		Model:     "openmed/deterministic-fixed-option",
		Input:     "Synthetic review priority is urgent.",
		Questions: []any{map[string]any{"type": "predicate", "name": "urgent"}},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	answers, err := response.AsOpenAICompatibleDecisionsResponse()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("answers:", len(answers.Answers))

	// Unload one model, or everything inactive with All: true.
	if _, err := client.UnloadModels(ctx, openmed.ModelUnloadRequest{
		ModelName: ptr("disease_detection_superclinical"),
	}); err != nil {
		log.Fatal(err)
	}
}

func ptr[T any](v T) *T { return &v }
```

### Custom `*http.Client`

Provide your own client for timeouts, transports, or test doubles:

```go
hc := &http.Client{Timeout: 30 * time.Second}
client, err := openmed.New("http://localhost:8080", openmed.WithHTTPClient(hc))
```

The SDK copies the supplied client's public configuration without copying its
internal synchronization state. If `CheckRedirect` is nil, redirects remain
disabled. A non-nil redirect policy is treated as an explicit override; take
particular care with 307/308 responses because Go may resend POST bodies that
contain clinical text or service credentials.

### Streaming and batch jobs

`PIIExtractStream` and `PIIDeidentifyStream` return an `*EventStream` that
reads the NDJSON response one event at a time. Each event must be a JSON object
with a non-empty `type`; `Event().Type` names it and `Event().Decode(&v)`
unmarshals the whole event into the struct or `JSONObject` you choose. Errors
name the route, never the event content.

```go
stream, err := client.PIIDeidentifyStream(ctx, openmed.PIIDeidentifyStreamRequest{
	Text:      longClinicalNote,
	Method:    openmed.DeidentificationMethodMask,
	ChunkSize: 2048,
})
if err != nil {
	log.Fatal(err)
}
defer stream.Close()
for stream.Next() {
	event := stream.Event()
	if event.Type == "chunk" {
		var chunk struct {
			RedactedText string `json:"redacted_text"`
		}
		if err := event.Decode(&chunk); err != nil {
			log.Fatal(err)
		}
		consumeRedactedText(chunk.RedactedText)
	}
}
if err := stream.Err(); err != nil {
	log.Fatal(err)
}

// Submit a batch de-identification job and poll it. Document IDs are echoed by
// the service, so keep them free of PHI. A retry key makes a repeated start
// return the original job.
id := "note-1"
job, err := client.CreateJob(ctx, openmed.DeidentifyJobRequest{
	Documents: []openmed.DeidentifyJobDocument{{ID: &id, Text: note}},
	Method:    openmed.DeidentificationMethodMask,
}, &openmed.CreateJobParams{IdempotencyKey: retryKey})
if err != nil {
	log.Fatal(err)
}
status, err := client.GetJob(ctx, fmt.Sprint(job["id"]))
```

## Error handling

Every non-2xx response is returned as a typed `*APIError`. It preserves the HTTP
status code and a valid JSON service error envelope with non-empty
`error.code` and `error.message`, including any `error.details`. If an upstream
proxy returns an empty, oversized, wrongly typed, or malformed body, the client
returns a synthetic `http_error` with nil details and does not retain that body;
the body may contain raw clinical text or credentials.

The default `error` string contains only the HTTP status. It deliberately omits
the service message and details so routine error logging does not copy possible
clinical text. Inspect the typed envelope explicitly only where that data can be
handled safely.

```go
_, err := client.PIIDeidentify(ctx, openmed.PIIDeidentifyRequest{
	Text:   "   ",
	Method: openmed.DeidentificationMethodMask,
}, nil)
if apiErr, ok := openmed.AsAPIError(err); ok {
	fmt.Println("status:", apiErr.StatusCode)
	fmt.Println("code:", apiErr.Code())
	fmt.Println("request ID:", apiErr.Envelope.Error.RequestID)
	// Inspect Message and Details only inside a PHI-approved handling path.
}
```

## Transport safety and response limits

Buffered JSON success responses are limited to 64 MiB by default. Configure a
different positive limit with `WithMaxResponseBodyBytes`. The NDJSON routes are
not buffered as a whole; each decoded event is limited to 4 MiB by default and
can be configured with `WithMaxStreamEventBytes`.

Cleartext HTTP is accepted for loopback hosts such as `localhost`, `127.0.0.1`,
and `::1`. Non-loopback services must use HTTPS. If transport security is
provided outside the application on a trusted, isolated network, callers can
make the cleartext exception explicit with `WithInsecureHTTP()`; never use that
option across an untrusted network.

Redirects are disabled by default, including when a custom `*http.Client` has a
nil `CheckRedirect`. This prevents POST bodies containing clinical text or a
SMART private key from being forwarded to a redirect target. Only provide a
non-nil redirect policy when that forwarding behavior is deliberate.

## Development

```bash
cd clients/go
go generate ./...   # rewrites client_gen.go from docs/api/openapi.json
go vet ./...
go test ./...
gofmt -l .   # must print nothing
```

`go generate` runs `python3 scripts/generate_rest_clients.py --target go` from
the repository root, which needs only the Python standard library. Never edit
`client_gen.go` by hand; change the OpenAPI document (or the generator) and
regenerate. `python3 scripts/generate_rest_clients.py --check` fails, naming the
file, when the committed output is stale.

The `go-rest-client` CI job runs on every pull request. It renders the client
from `docs/api/openapi.json` and fails, naming `clients/go/client_gen.go`, when
the committed file differs, whether from a hand edit or from an OpenAPI change
that was not regenerated. It then requires `gofmt -l .` to print nothing and
runs `go vet ./...` and `go test ./...` with Go 1.22 and `GOTOOLCHAIN=local`.
`tests/unit/service/test_go_client_parity.py` runs the same diff in the Python
suite.

Runnable examples for `New`, `Client.PIIDeidentify`, `Client.PIIDeidentifyStream`
and `AsAPIError` live in `example_test.go`. They call an in-process
`httptest` server that returns synthetic JSON, so they need no running service.
They appear in the rendered package documentation (pkg.go.dev or `pkgsite`) and
are checked by `go test` against their `// Output:` blocks.

The module is pure Go with no cgo. On toolchains where the host linker rejects
the default external link (for example a Homebrew Go build paired with a newer
Xcode linker), build and test with the internal linker: `CGO_ENABLED=0 go test ./...`.
