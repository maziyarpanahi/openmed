// Package openmed is a dependency-light Go client for the OpenMed REST service,
// built on the standard library net/http package.
//
// The operation methods and the request and response types in client_gen.go
// are generated from the committed OpenAPI document (docs/api/openapi.json) by
// scripts/generate_rest_clients.py: every OpenAPI operation has exactly one
// method on Client and every component schema has one type. This file holds
// the hand-written runtime those methods share: base-URL validation, the
// redirect policy, bounded reads, the typed *APIError for non-2xx responses and
// the NDJSON event reader of the streaming routes.
//
// Every method takes a context.Context for cancellation and deadlines. Errors
// carry status codes, route templates and field names, never request text,
// path parameter values or unrecognized response bodies.
package openmed

//go:generate python3 ../../scripts/generate_rest_clients.py --target go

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
	"strconv"
	"strings"
)

// DefaultBaseURL is the base URL assumed when none is provided.
const DefaultBaseURL = "http://localhost:8080"

// DefaultMaxResponseBodyBytes bounds buffered JSON responses. Streaming
// responses are read incrementally and are not subject to this total limit.
const DefaultMaxResponseBodyBytes int64 = 64 << 20

// DefaultMaxStreamEventBytes bounds one NDJSON event returned by a streaming
// route. The total stream remains unbounded and is consumed incrementally.
const DefaultMaxStreamEventBytes = 4 << 20

const maxErrorBodyBytes int64 = 1 << 20

// ErrResponseTooLarge is returned when a buffered success response exceeds the
// configured response-body limit.
var ErrResponseTooLarge = errors.New("openmed: response body exceeds configured limit")

// JSONObject is an untyped JSON object. The generated types use it wherever the
// OpenAPI document declares a free-form object.
type JSONObject = map[string]any

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

// ErrorEnvelope mirrors the standardized service error body: {"error": {...}}.
type ErrorEnvelope struct {
	Error ErrorBody `json:"error"`
}

// ErrorBody is the inner error payload returned by the service.
type ErrorBody struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	Details   any    `json:"details"`
	RequestID string `json:"request_id,omitempty"`
}

// APIError is returned for any non-2xx response. It preserves the HTTP status
// code and the parsed service error envelope.
type APIError struct {
	StatusCode int
	Envelope   ErrorEnvelope
}

// Error implements the error interface with a status-only summary. Service
// messages and details remain available on Envelope but are omitted here so
// routine error logging does not copy possible clinical text.
func (e *APIError) Error() string {
	return fmt.Sprintf("openmed: request failed with status %d", e.StatusCode)
}

// Code returns the service error code from the envelope.
func (e *APIError) Code() string { return e.Envelope.Error.Code }

// Details returns the service error details from the envelope.
func (e *APIError) Details() any { return e.Envelope.Error.Details }

// AsAPIError reports whether err is (or wraps) an *APIError and returns it.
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

// Client is a REST client for the OpenMed service. The zero value is not ready
// for use; construct one with New. The generated methods in client_gen.go are
// safe for concurrent use.
type Client struct {
	baseURL              string
	httpClient           *http.Client
	maxResponseBodyBytes int64
	maxStreamEventBytes  int
	allowInsecureHTTP    bool
}

// Option configures a Client.
type Option func(*Client)

// WithHTTPClient sets a custom *http.Client (for timeouts, transports, redirect
// policy, or test doubles). A nil client is ignored. The configuration is
// copied without copying the client's internal synchronization state. When the
// supplied client has no CheckRedirect policy, redirects remain disabled. A
// non-nil policy is treated as an explicit override.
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
func WithInsecureHTTP() Option {
	return func(c *Client) {
		c.allowInsecureHTTP = true
	}
}

// WithMaxResponseBodyBytes sets the maximum size of a buffered JSON success
// response. Non-positive values are ignored. Streaming bodies are not buffered
// and are governed by WithMaxStreamEventBytes instead.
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
func (c *Client) BaseURL() string { return c.baseURL }

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

// request is one operation call assembled by a generated method. path is the
// OpenAPI path template; it doubles as the value-free label in errors.
type request struct {
	method     string
	path       string
	pathParams []pathParam
	query      url.Values
	header     http.Header
	body       any
	hasBody    bool
}

type pathParam struct {
	name  string
	value string
}

func newRequest(method, path string) *request {
	return &request{method: method, path: path, query: url.Values{}, header: http.Header{}}
}

func (r *request) pathParam(name, value string) {
	r.pathParams = append(r.pathParams, pathParam{name: name, value: value})
}

// queryRequired always sends the parameter.
func (r *request) queryRequired(name, value string) {
	r.query.Set(name, value)
}

// queryString sends an optional string parameter when it is not empty.
func (r *request) queryString(name, value string) {
	if value != "" {
		r.query.Set(name, value)
	}
}

func (r *request) queryBool(name string, value *bool) {
	if value != nil {
		r.query.Set(name, strconv.FormatBool(*value))
	}
}

func (r *request) queryInt(name string, value *int) {
	if value != nil {
		r.query.Set(name, strconv.Itoa(*value))
	}
}

func (r *request) queryNumber(name string, value *float64) {
	if value != nil {
		r.query.Set(name, strconv.FormatFloat(*value, 'g', -1, 64))
	}
}

// setHeader sends an optional header when it is not empty.
func (r *request) setHeader(name, value string) {
	if value != "" {
		r.header.Set(name, value)
	}
}

func (r *request) setBody(body any) {
	r.body = body
	r.hasBody = true
}

// target returns the request URL. Path parameter values are escaped and must
// not be empty or a dot segment, which would change the route.
func (r *request) target(baseURL string) (string, error) {
	path := r.path
	for _, param := range r.pathParams {
		if strings.TrimSpace(param.value) == "" || param.value == "." || param.value == ".." {
			return "", fmt.Errorf(
				"openmed: %s: path parameter %s must not be empty or a dot path segment",
				r.path,
				param.name,
			)
		}
		path = strings.Replace(path, "{"+param.name+"}", url.PathEscape(param.value), 1)
	}
	target := baseURL + path
	if len(r.query) > 0 {
		target += "?" + r.query.Encode()
	}
	return target, nil
}

// call sends a JSON request and decodes a 2xx JSON response into out, which may
// be nil when the operation declares no response body.
func (c *Client) call(ctx context.Context, r *request, out any) error {
	resp, err := c.send(ctx, r, "application/json")
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return apiErrorFromResponse(resp)
	}
	body, err := readBounded(resp.Body, c.maxResponseBodyBytes)
	if err != nil {
		return fmt.Errorf("openmed: read %s response: %w", r.path, err)
	}
	if out == nil {
		return nil
	}
	label := r.path + " response"
	if target, ok := out.(*any); ok {
		if err := json.Unmarshal(body, target); err != nil {
			return decodeError(label, err)
		}
		return nil
	}
	return decodeJSONObject(label, body, out)
}

// stream sends a JSON request and returns the NDJSON response as an
// EventStream.
func (c *Client) stream(ctx context.Context, r *request) (*EventStream, error) {
	resp, err := c.send(ctx, r, "application/x-ndjson")
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		return nil, apiErrorFromResponse(resp)
	}
	if !isNDJSONContentType(resp.Header.Get("Content-Type")) {
		_ = resp.Body.Close()
		return nil, fmt.Errorf("openmed: %s returned a non-NDJSON response", r.path)
	}
	scanner := bufio.NewScanner(resp.Body)
	initialBufferSize := 64 << 10
	if c.maxStreamEventBytes < initialBufferSize {
		initialBufferSize = c.maxStreamEventBytes
	}
	scanner.Buffer(make([]byte, initialBufferSize), c.maxStreamEventBytes)
	return &EventStream{label: r.path, body: resp.Body, scanner: scanner}, nil
}

func (c *Client) send(ctx context.Context, r *request, accept string) (*http.Response, error) {
	target, err := r.target(c.baseURL)
	if err != nil {
		return nil, err
	}
	var reader io.Reader
	if r.hasBody {
		if r.body == nil {
			return nil, fmt.Errorf("openmed: %s request body is required", r.path)
		}
		encoded, err := json.Marshal(r.body)
		if err != nil {
			return nil, fmt.Errorf("openmed: encode %s request: %w", r.path, err)
		}
		reader = bytes.NewReader(encoded)
	}

	req, err := http.NewRequestWithContext(ctx, r.method, target, reader)
	if err != nil {
		return nil, fmt.Errorf("openmed: build %s request", r.path)
	}
	for name, values := range r.header {
		for _, value := range values {
			req.Header.Add(name, value)
		}
	}
	req.Header.Set("Accept", accept)
	if r.hasBody {
		req.Header.Set("Content-Type", "application/json")
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf(
			"openmed: %s %s: %w",
			r.method,
			r.path,
			transportErrorCause(err),
		)
	}
	return resp, nil
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

// StreamEvent is one NDJSON event of a streaming route. Type is the event's
// "type" member; Raw holds the whole JSON object for Decode.
type StreamEvent struct {
	Type string
	Raw  json.RawMessage
}

// Decode unmarshals the whole event into v, for example a struct with the
// fields of the event type at hand or a JSONObject.
func (e StreamEvent) Decode(v any) error {
	if err := json.Unmarshal(e.Raw, v); err != nil {
		return decodeError("stream event", err)
	}
	return nil
}

// EventStream incrementally decodes an NDJSON response, one bounded event at a
// time. Callers must close the stream, normally with defer.
type EventStream struct {
	label   string
	body    io.ReadCloser
	scanner *bufio.Scanner
	event   StreamEvent
	err     error
	closed  bool
}

// Next advances to the next event. It returns false at EOF or after an error.
// Blank lines are skipped.
func (s *EventStream) Next() bool {
	if s == nil || s.closed || s.err != nil {
		return false
	}
	for {
		if !s.scanner.Scan() {
			if err := s.scanner.Err(); err != nil {
				s.err = fmt.Errorf("openmed: read %s event: %w", s.label, err)
			}
			_ = s.closeBody()
			return false
		}
		line := bytes.TrimSpace(s.scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		event, err := decodeStreamEvent(s.label, line)
		if err != nil {
			s.err = err
			_ = s.closeBody()
			return false
		}
		s.event = event
		return true
	}
}

// Event returns the event decoded by the most recent successful Next call.
func (s *EventStream) Event() StreamEvent {
	if s == nil {
		return StreamEvent{}
	}
	return s.event
}

// Err returns the first read or decoding error, if any.
func (s *EventStream) Err() error {
	if s == nil {
		return nil
	}
	return s.err
}

// Close closes the response body. It is safe to call more than once.
func (s *EventStream) Close() error {
	if s == nil {
		return nil
	}
	return s.closeBody()
}

func (s *EventStream) closeBody() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.body.Close()
}

func decodeStreamEvent(label string, line []byte) (StreamEvent, error) {
	if line[0] != '{' {
		return StreamEvent{}, fmt.Errorf("openmed: %s event is not a JSON object", label)
	}
	var head struct {
		Type any `json:"type"`
	}
	if err := json.Unmarshal(line, &head); err != nil {
		return StreamEvent{}, decodeError(label+" event", err)
	}
	eventType, ok := head.Type.(string)
	if !ok || strings.TrimSpace(eventType) == "" {
		return StreamEvent{}, fmt.Errorf("openmed: %s event has no type", label)
	}
	raw := make(json.RawMessage, len(line))
	copy(raw, line)
	return StreamEvent{Type: eventType, Raw: raw}, nil
}

// ---------------------------------------------------------------------------
// JSON helpers used by client_gen.go
// ---------------------------------------------------------------------------

func decodeJSONObject(label string, body []byte, out any) error {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return fmt.Errorf("openmed: %s is not a JSON object", label)
	}
	if err := json.Unmarshal(trimmed, out); err != nil {
		return decodeError(label, err)
	}
	return nil
}

// decodeError describes a JSON decoding failure by offset, type and field name
// only, so it never repeats input text.
func decodeError(label string, err error) error {
	var syntaxErr *json.SyntaxError
	if errors.As(err, &syntaxErr) {
		return fmt.Errorf("openmed: decode %s: invalid JSON at offset %d", label, syntaxErr.Offset)
	}
	var typeErr *json.UnmarshalTypeError
	if errors.As(err, &typeErr) {
		return fmt.Errorf(
			"openmed: decode %s: field %q cannot hold a JSON %s",
			label,
			typeErr.Field,
			typeErr.Value,
		)
	}
	return fmt.Errorf("openmed: decode %s: invalid JSON", label)
}

// marshalWithExtra encodes the declared fields of an open object and adds the
// undeclared ones; a declared field wins over an Extra entry of the same name.
func marshalWithExtra(declared any, extra map[string]any) ([]byte, error) {
	encoded, err := json.Marshal(declared)
	if err != nil || len(extra) == 0 {
		return encoded, err
	}
	merged := make(map[string]json.RawMessage, len(extra))
	for key, value := range extra {
		raw, err := json.Marshal(value)
		if err != nil {
			return nil, err
		}
		merged[key] = raw
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(encoded, &fields); err != nil {
		return nil, err
	}
	for key, value := range fields {
		merged[key] = value
	}
	return json.Marshal(merged)
}

// unmarshalWithExtra decodes the declared fields of an open object into
// declared and returns the remaining members.
func unmarshalWithExtra(data []byte, declared any, names []string) (map[string]any, error) {
	if err := json.Unmarshal(data, declared); err != nil {
		return nil, err
	}
	var all map[string]any
	if err := json.Unmarshal(data, &all); err != nil {
		return nil, err
	}
	for _, name := range names {
		delete(all, name)
	}
	if len(all) == 0 {
		return nil, nil
	}
	return all, nil
}

func cloneRaw(data []byte) json.RawMessage {
	if data == nil {
		return nil
	}
	out := make(json.RawMessage, len(data))
	copy(out, data)
	return out
}

func marshalRaw(raw json.RawMessage) ([]byte, error) {
	if len(raw) == 0 {
		return []byte("null"), nil
	}
	return cloneRaw(raw), nil
}

// decodeVariant decodes a union response into the variant the caller expects.
func decodeVariant(raw json.RawMessage, out any) error {
	return decodeJSONObject("response variant", raw, out)
}

// ---------------------------------------------------------------------------
// Transport helpers
// ---------------------------------------------------------------------------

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
