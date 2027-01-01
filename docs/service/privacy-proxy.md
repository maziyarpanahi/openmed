# Local privacy proxy

OpenMed includes a small OpenAI-compatible chat-completions boundary for
applications that already speak the common message-completion protocol. It
listens locally, redacts text before calling an injected inference transport,
and restores the placeholders only in the local response.

The proxy exposes both `POST /v1/chat/completions` and
`POST /chat/completions`. Both routes require a single
`Content-Type: application/json` header and accept parameters such as
`charset=utf-8`. A missing, repeated, or unsupported content type returns
HTTP 415 with the reason `unsupported_content_type` before the proxy reads
the request body.

Send requests using this JSON shape.

```json
{
  "model": "local-fixture",
  "messages": [
    {"role": "user", "content": "Contact Avery Example at 555-0100."}
  ]
}
```

Create the app with a local transport. The transport receives a copied request
mapping whose text leaves contain deterministic `OPENMED_PHI` placeholders;
the in-memory replacement map is not passed in metadata and is discarded when
the request finishes.

```python
from typing import Any

from openmed.service.privacy_proxy import create_app


def local_transport(payload: dict[str, Any], **_: Any) -> str:
    # Call an on-device model here. `payload` is already redacted.
    return payload["messages"][-1]["content"]


app = create_app(transport=local_transport)
```

Run that application with:

```bash
uvicorn my_proxy:app --host 127.0.0.1 --port 8081
```

The module-level `openmed.service.privacy_proxy.app` is import-safe, but has no
transport configured and therefore rejects completion requests with a
PHI-free `503` response. It never creates a network client. Inject an
explicitly local transport before serving requests.

Set `"stream": true` to receive standard server-sent events. The transport
may return text chunks, OpenAI-style chunk mappings, or a synchronous or
asynchronous iterable of either. Placeholder tokens split across chunks are
buffered until they can be restored; the replacement map itself is never sent
as an event.

## Inbound protections

`create_app` uses the same inbound controls as the REST service. They run in
this order, and the first two read headers only:

1. **Trusted host.** Only `localhost`, `127.0.0.1` and `[::1]` are accepted
   by default, with any port. Any other `Host` header, such as a DNS
   rebinding name, gets `400 bad_request` before the body is read.
2. **Authentication (opt-in).** When enabled, missing, invalid or
   under-scoped credentials get `401` or `403` before the body is read.
   `GET /health` stays open.
3. **Request size.** Bodies over the byte limit get
   `413 request_size_exceeded` before JSON parsing. Chunked bodies are
   counted as they arrive.

After parsing, the proxy checks the message count and the total characters
across every text value it would redact. Both checks run before the extractor
or the transport is called. Streaming responses also have a wall-clock bound.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS` | `localhost,127.0.0.1,[::1]` | Comma-separated `Host` allowlist. `*` is refused. |
| `OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES` | `16777216` (16 MiB) | Largest request body, from 1 byte to 256 MiB. |
| `OPENMED_PRIVACY_PROXY_MAX_MESSAGES` | `256` | Most messages in one request. |
| `OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS` | `1000000` | Most characters across all redacted text values. |
| `OPENMED_PRIVACY_PROXY_MAX_STREAM_SECONDS` | `300` | Longest wall-clock time for one streaming response. |

`create_app` also takes `trusted_hosts`, `operational_limits` (an
`OperationalLimits`), `limits` (a `PrivacyProxyLimits`) and `auth_config` (a
`ServiceAuthConfig`). An argument overrides its setting. An invalid setting
stops app creation with an error that names the setting but never echoes its
value.

Authentication reuses the REST service settings and is off unless
`OPENMED_SERVICE_AUTH_ENABLED=true`. API keys
(`OPENMED_SERVICE_AUTH_API_KEYS`) and JWT bearer tokens
(`OPENMED_SERVICE_AUTH_JWKS` or `OPENMED_SERVICE_AUTH_JWKS_FILE`) work as
described in [REST authentication](../serving/authentication.md). Both
completion routes require the `pii:write` scope, the same scope as
`POST /privacy-gateway/complete`. They require credentials even when
`OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT=false`. To use other scopes, pass an
`auth_config` whose `route_scopes` already lists the two routes.

```bash
OPENMED_SERVICE_AUTH_ENABLED=true \
OPENMED_SERVICE_AUTH_API_KEYS='[{"id": "proxy", "key_hash": "sha256:<sha256-hex-digest>", "scopes": ["pii:write"]}]' \
uvicorn my_proxy:app --host 127.0.0.1 --port 8081
```

When the stream bound passes, the proxy stops reading from the transport and
cancels an asynchronous transport. A synchronous iterator cannot be
interrupted while it blocks, so the bound is checked after each chunk and a
late chunk is dropped. The stream then ends with a `privacy_proxy_timeout`
event and no `[DONE]` marker. The response status is already `200` by then,
so clients must read the error event.

The resolved settings are kept on `app.state.trusted_hosts`,
`app.state.operational_limits` and `app.state.auth`. A deployment check can
read them without sending a request. They hold no raw credentials.

## Error codes

Proxy errors share one envelope:
`{"error": {"code": ..., "message": ..., "details": {"reason": ...}}}`. The
message is fixed, and no error carries message text, placeholders or the
replacement map.

| Status | Code | Reasons |
| --- | --- | --- |
| 400 | `bad_request` | Untrusted `Host` header (shared service envelope) |
| 401 / 403 / 429 | `authentication_required`, `invalid_credentials`, `forbidden`, `auth_rate_limited` | Shared service auth envelope |
| 413 | `request_size_exceeded` | Body over the byte limit (shared operational-limit envelope) |
| 400 | `privacy_proxy_invalid_request` | `invalid_json`, `messages_required`, `invalid_message`, `message_role_required`, `message_content_required`, `model_invalid`, `stream_invalid`, `request_id_invalid` |
| 413 | `privacy_proxy_limit_exceeded` | `message_count_exceeded`, `text_length_exceeded` |
| 400 | `privacy_proxy_redaction_failed` | `redaction_failed`, `outbound_tripwire_detected`, `placeholder_collision` and policy reasons |
| 502 | `privacy_proxy_transport_failed` | `transport_failed`, `transport_not_callable`, `invalid_transport_response` |
| 502 | `privacy_proxy_response_rejected` | `response_rejected`, `duplicate_placeholder`, `mangled_placeholder`, `invalid_stream_chunk` and restoration reasons |
| 502 | `privacy_proxy_error` | `privacy_proxy_error` (unexpected failure) |
| 503 | `privacy_proxy_not_configured` | `missing_transport` |
| Stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |

These checks cover inbound requests only. The transport you inject still
decides where redacted payloads go.

This is a privacy boundary, not a compliance certification or a clinical
decision system. Use synthetic fixtures in development and validate residual
risk for the deployment context.

## Reason codes

Every proxy error uses the same PHI-free body. The message is constant, and
`details.reason` says which check failed:

```json
{
  "error": {
    "code": "privacy_proxy_invalid_request",
    "message": "Privacy proxy request failed",
    "details": {"reason": "messages_required"}
  }
}
```

Status `400` and `415` mean the proxy refused the request: either the request
is malformed or local redaction blocked it before anything left the machine.
Status `502` and `503` mean the proxy or its transport could not complete a
valid request. With `"stream": true`, errors that occur after the stream has
started arrive as a final `data:` event with the same body, because the HTTP
status has already been sent as `200`.

<!-- privacy-proxy-reason-codes:start -->
| Reason | Status | `error.code` | Meaning | What to do |
| --- | --- | --- | --- | --- |
| `invalid_request` | 400 | `privacy_proxy_invalid_request` | The body is valid JSON but not an object. | Send a JSON object. |
| `invalid_json` | 400 | `privacy_proxy_invalid_request` | The body is not valid JSON. | Send a valid JSON body. |
| `messages_required` | 400 | `privacy_proxy_invalid_request` | `messages` is missing, not a list, or empty. | Send at least one message. |
| `invalid_message` | 400 | `privacy_proxy_invalid_request` | An item in `messages` is not an object. | Send each message as an object. |
| `message_role_required` | 400 | `privacy_proxy_invalid_request` | A message has a missing or blank `role`. | Set `role` on every message. |
| `message_content_required` | 400 | `privacy_proxy_invalid_request` | A message has no `content`, `tool_calls` or `function_call`. | Add content to the message. |
| `model_invalid` | 400 | `privacy_proxy_invalid_request` | `model` is not a non-empty string. | Send a model name or omit the field. |
| `stream_invalid` | 400 | `privacy_proxy_invalid_request` | `stream` is not a boolean. | Send `true` or `false`. |
| `request_id_invalid` | 400 | `privacy_proxy_invalid_request` | The `X-Request-ID` header is not 1-128 characters from `A-Z`, `a-z`, `0-9`, `_`, `.`, `:` and `-`. | Fix or omit the header. |
| `unsupported_content_type` | 415 | `privacy_proxy_invalid_request` | The `Content-Type` header is missing, repeated, or not `application/json`. | Send one `Content-Type: application/json` header. |
| `message_count_exceeded` | 413 | `privacy_proxy_limit_exceeded` | The request has more messages than `OPENMED_PRIVACY_PROXY_MAX_MESSAGES` allows. | Send fewer messages or raise the limit. |
| `text_length_exceeded` | 413 | `privacy_proxy_limit_exceeded` | The text the proxy would redact is longer in total than `OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS` allows. | Send shorter text or raise the limit. |
| `limit_exceeded` | 413 | `privacy_proxy_limit_exceeded` | The general code for a request over a message or text limit. | Check the message and text limits. |
| `stream_duration_exceeded` | Stream event | `privacy_proxy_timeout` | A streaming response ran longer than `OPENMED_PRIVACY_PROXY_MAX_STREAM_SECONDS`; the stream ends with this error event. | Ask for a shorter answer or raise the limit. |
| `redaction_failed` | 400 | `privacy_proxy_redaction_failed` | The local detector or redaction step failed. | Check the detector or model installation; the request was not forwarded. |
| `outbound_tripwire_detected` | 400 | `privacy_proxy_redaction_failed` | The independent tripwire scan found possible PHI left after redaction. | Treat it as a blocked request; review the detector and policy. |
| `redaction_confidence_below_threshold` | 400 | `privacy_proxy_redaction_failed` | A detected entity scored below the policy's minimum confidence. | Review the policy threshold or the detector model. |
| `disallowed_entity_category` | 400 | `privacy_proxy_redaction_failed` | The policy forbids forwarding text containing a detected category. | Remove that content or change the policy. |
| `missing_entity_offsets` | 400 | `privacy_proxy_redaction_failed` | The detector returned an entity without character offsets. | Fix the injected extractor. |
| `invalid_entity_offsets` | 400 | `privacy_proxy_redaction_failed` | The detector returned offsets outside the text or with an end that is not after the start. | Fix the injected extractor. |
| `overlapping_entity_spans` | 400 | `privacy_proxy_redaction_failed` | The detector returned overlapping entity spans. | Fix the injected extractor. |
| `placeholder_collision` | 400 | `privacy_proxy_redaction_failed` | Redaction produced a placeholder that was already used in the request. | Retry; report it if it repeats. |
| `missing_transport` | 503 | `privacy_proxy_not_configured` | No transport is configured, for example on the module-level `app`. | Create the app with `create_app(transport=...)`. |
| `transport_failed` | 502 | `privacy_proxy_transport_failed` | The transport raised an exception. | Check the local model server. |
| `transport_not_callable` | 502 | `privacy_proxy_transport_failed` | The transport is not callable and has no usable `complete` or `stream` method. | Pass a callable transport. |
| `invalid_transport_response` | 502 | `privacy_proxy_transport_failed` | The transport response has no text content the proxy can read. | Return text, an OpenAI-style response, or a mapping with `content`. |
| `response_rejected` | 502 | `privacy_proxy_response_rejected` | The response could not be restored safely. | Check the transport output format. |
| `invalid_stream_chunk` | 502 | `privacy_proxy_response_rejected` | A stream chunk is not text, a mapping, or a valid chunk shape. | Yield text or OpenAI-style chunk mappings. |
| `mangled_placeholder` | 502 | `privacy_proxy_response_rejected` | A placeholder in a streamed chunk was altered and cannot be restored. | Make the model keep placeholder tokens unchanged. |
| `malformed_placeholder` | 502 | `privacy_proxy_response_rejected` | The response contains a placeholder-like token with an invalid shape. | Make the model keep placeholder tokens unchanged. |
| `unknown_placeholder` | 502 | `privacy_proxy_response_rejected` | The response contains a placeholder that this request never issued. | Make the model keep placeholder tokens unchanged. |
| `duplicate_placeholder` | 502 | `privacy_proxy_response_rejected` | A placeholder appears more often than the restoration policy allows. | Check whether the model repeats placeholder tokens. |
| `duplicate_mapping_placeholder` | 502 | `privacy_proxy_response_rejected` | The request's replacement map defines a placeholder twice. | Report it; this indicates a redaction bug. |
| `restoration_limit_exceeded` | 502 | `privacy_proxy_response_rejected` | The response or mapping exceeded a restoration size or count limit. | Shorten the response or raise the restoration limits. |
| `invalid_request_scope` | 502 | `privacy_proxy_response_rejected` | The restoration state is not valid for this request. | Report it; this indicates a state bug. |
| `unsupported_response_content` | 502 | `privacy_proxy_response_rejected` | The response is not text or JSON-like content. | Return text or JSON-compatible values. |
| `duplicate_response_key` | 502 | `privacy_proxy_response_rejected` | Restoring placeholders in object keys would merge two keys. | Avoid placeholders in response object keys. |
| `inbound_restoration_error` | 502 | `privacy_proxy_response_rejected` | The replacement map or response content could not be read. | Check the transport output encoding. |
| `privacy_proxy_error` | 502 | `privacy_proxy_error` | An unexpected internal error occurred. | Retry; report it if it repeats. |

The lower-level Python APIs `OutboundRequestPrivacyFilter`,
`RequestStateStore` and `InboundRestorationStore` raise exceptions with a
`reason_code` attribute instead of returning HTTP responses. They reuse the
codes above where the meaning is the same and add these:

| Reason | Raised as | Meaning | What to do |
| --- | --- | --- | --- |
| `outbound_privacy_error` | `OutboundPrivacyError` | An outbound privacy check failed. | Inspect the exception type. |
| `invalid_request_id` | `OutboundPrivacyError` | `request_id` contains unsupported characters. | Use 1-128 characters from `A-Z`, `a-z`, `0-9`, `_`, `.`, `:` and `-`. |
| `redactor_required` | `RedactorRequiredError` | No callable local redactor is configured. | Pass `redactor` or `redact`. |
| `unsupported_request_body` | `UnsupportedRequestBodyError` | The body is not a JSON object with supported message content. | Send JSON chat messages. |
| `redaction_incomplete` | `RedactionOutputError` | The redacted output still contains a replaced original value. | Fix the redactor; nothing was sent. |
| `replacement_collision` | `RedactionError` | One replacement token maps to two different values. | Make the redactor's tokens unique per value. |
| `replacement_state_error` | `ReplacementStateError` | Request replacement state could not be kept. | Inspect the exception type. |
| `invalid_replacement_state` | `ReplacementStateError` | Replacement state cannot become inbound restoration state. | Check the replacement tokens and request id. |
| `duplicate_request_state` | `ReplacementStateError` | State already exists for this request id. | Use a new request id per request. |
| `replacement_state_limit` | `ReplacementStateLimitError` | The state store is full. | Remove finished requests with `pop` or `discard`, or raise `max_entries`. |
| `replacement_state_not_found` | `RequestStateNotFoundError` | No state exists for this request id. | Call `save` before `get` or `pop`. |
| `missing_request_state` | `UnknownRequestStateError` | No inbound restoration state exists for this request. | Call `put` before restoring the response. |
<!-- privacy-proxy-reason-codes:end -->
