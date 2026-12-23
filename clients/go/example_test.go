package openmed_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"

	openmed "github.com/maziyarpanahi/openmed/clients/go/v5"
)

// The examples below run against in-process httptest servers that return
// synthetic JSON, so they need no running OpenMed service and send no data off
// the machine. Real callers pass the base URL of their own service instead.

func ExampleNew() {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"status":"healthy","service":"openmed-rest","version":"0.0.0-example","profile":"dev"}`)
	}))
	defer server.Close()

	// httptest listens on loopback, where cleartext HTTP is already accepted.
	// WithInsecureHTTP is passed here only because this is a local test server;
	// never use it for a service reached across an untrusted network.
	client, err := openmed.New(
		server.URL,
		openmed.WithHTTPClient(server.Client()),
		openmed.WithInsecureHTTP(),
	)
	if err != nil {
		log.Fatal(err)
	}
	health, err := client.Health(context.Background())
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(health["status"], health["service"])

	// Without the option, a cleartext URL for a non-loopback host is refused.
	_, err = openmed.New("http://openmed.example:8080")
	fmt.Println(err)
	// Output:
	// healthy openmed-rest
	// openmed: invalid base URL: use HTTPS for non-loopback hosts or explicitly pass WithInsecureHTTP
}

func ExampleClient_PIIDeidentify() {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req openmed.PIIDeidentifyRequest
		if r.Method != http.MethodPost || r.URL.Path != "/pii/deidentify" ||
			json.NewDecoder(r.Body).Decode(&req) != nil || req.Method != openmed.DeidentificationMethodMask {
			http.Error(w, "unexpected request", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{
			"original_text": "Synthetic note for example-person.",
			"deidentified_text": "Synthetic note for [NAME].",
			"pii_entities": [{"text": "example-person", "label": "NAME",
				"entity_type": "NAME", "confidence": 0.99, "start": 19, "end": 33}],
			"method": "mask",
			"timestamp": "2000-01-01T00:00:00Z",
			"num_entities_redacted": 1
		}`)
	}))
	defer server.Close()

	client, err := openmed.New(server.URL, openmed.WithHTTPClient(server.Client()))
	if err != nil {
		log.Fatal(err)
	}
	result, err := client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{
		Text:   "Synthetic note for example-person.",
		Method: openmed.DeidentificationMethodMask,
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	// The OpenAPI document declares only the optional receipt member, so the
	// rest of the result is read from Extra, where JSON numbers are float64.
	fmt.Println(result.Extra["deidentified_text"])
	entities, _ := result.Extra["pii_entities"].([]any)
	for _, raw := range entities {
		entity := raw.(map[string]any)
		fmt.Printf("%s at [%v, %v)\n", entity["label"], entity["start"], entity["end"])
	}
	// Output:
	// Synthetic note for [NAME].
	// NAME at [19, 33)
}

func ExampleClient_PIIDeidentifyStream() {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		io.WriteString(w, `{"type":"chunk","index":0,"redacted_text":"Synthetic note for [NAME]."}`+"\n")
		io.WriteString(w, `{"type":"chunk","index":1,"redacted_text":" Follow-up in [DATE]."}`+"\n")
		io.WriteString(w, `{"type":"done"}`+"\n")
	}))
	defer server.Close()

	client, err := openmed.New(server.URL, openmed.WithHTTPClient(server.Client()))
	if err != nil {
		log.Fatal(err)
	}
	stream, err := client.PIIDeidentifyStream(context.Background(), openmed.PIIDeidentifyStreamRequest{
		Text:      "Synthetic note for example-person. Follow-up in example-month.",
		Method:    openmed.DeidentificationMethodMask,
		ChunkSize: 32,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer stream.Close()
	for stream.Next() {
		event := stream.Event()
		var chunk struct {
			RedactedText string `json:"redacted_text"`
		}
		if err := event.Decode(&chunk); err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s %q\n", event.Type, chunk.RedactedText)
	}
	if err := stream.Err(); err != nil {
		log.Fatal(err)
	}
	// Output:
	// chunk "Synthetic note for [NAME]."
	// chunk " Follow-up in [DATE]."
	// done ""
}

func ExampleAsAPIError() {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnprocessableEntity)
		fmt.Fprint(w, `{"error":{"code":"validation_error","message":"text must not be blank",`+
			`"details":null,"request_id":"example-request"}}`)
	}))
	defer server.Close()

	client, err := openmed.New(server.URL, openmed.WithHTTPClient(server.Client()))
	if err != nil {
		log.Fatal(err)
	}
	_, err = client.PIIDeidentify(context.Background(), openmed.PIIDeidentifyRequest{
		Text:   "   ",
		Method: openmed.DeidentificationMethodMask,
	}, nil)
	// The error string carries only the status, so it is safe to log.
	fmt.Println(err)
	if apiErr, ok := openmed.AsAPIError(err); ok {
		fmt.Println("status:", apiErr.StatusCode)
		fmt.Println("code:", apiErr.Code())
		fmt.Println("request ID:", apiErr.Envelope.Error.RequestID)
	}

	// Errors that did not come from a service response are not API errors.
	_, ok := openmed.AsAPIError(errors.New("connection refused"))
	fmt.Println("API error:", ok)
	// Output:
	// openmed: request failed with status 422
	// status: 422
	// code: validation_error
	// request ID: example-request
	// API error: false
}
