# Local privacy proxy

The privacy proxy is a local HTTP endpoint for applications that already call
a language model. It accepts two request shapes:

- **OpenAI-shaped** chat completions at `POST /v1/chat/completions`.
- **Messages-shaped** requests, the Anthropic Messages API shape, at
  `POST /v1/messages`.

For each request the proxy redacts identifiers locally, sends only the
redacted request to the configured transport, and restores the placeholders
in the reply before the application sees it. The replacement map lives in
memory for one request. It never appears in transport metadata, responses,
errors or logs.

!!! warning "A privacy boundary, not a compliance certification"
    The proxy reduces what leaves the machine. It does not certify a
    deployment as compliant with HIPAA, GDPR or any other regulation, it makes
    no clinical decisions, and a detector can miss an identifier. Use
    synthetic data in development and validate residual risk for each
    deployment.

## Quick start

### 1. Describe the proxy

`openmed proxy serve` reads one TOML file. This one serves both request
shapes on the loopback interface; every other key keeps its default. The
[configuration file](#configuration-file) section lists all keys.

```toml
# proxy.toml
schema_version = 1

[listen]
host = "127.0.0.1"
port = 8787

[api]
shapes = ["openai_chat_completions", "anthropic_messages"]
```

### 2. Check and start it

```bash
pip install "openmed[service]"
openmed proxy check --config proxy.toml
openmed proxy serve --config proxy.toml
```

`check` validates the file and prints the value-free effective configuration
without opening a socket. `serve` refuses a non-loopback bind unless
authentication is enabled. See [Command line](#command-line).

The proxy reaches a model only through a configured transport. Without one,
completion requests fail closed with `503 privacy_proxy_not_configured` and no
network call, and `GET /health` reports `"transport_configured": false`. To
serve an on-device model from Python, see [Python API](#python-api).

### 3. Point a client at it

Clients keep their request code and change only the base URL.

| Client shape | Base URL | Usual SDK setting |
| --- | --- | --- |
| OpenAI-shaped | `http://127.0.0.1:8787/v1` | `base_url` argument or `OPENAI_BASE_URL` |
| Messages-shaped | `http://127.0.0.1:8787` | `base_url` argument or `ANTHROPIC_BASE_URL` |

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
```

Messages SDKs append `/v1/messages` themselves. A base URL that already ends
in `/v1` also works, through `POST /chat/completions` and `POST /messages`.
SDKs usually insist on an API key value. With proxy authentication off, any
placeholder value works. The proxy never forwards an inbound `Authorization`
or `x-api-key` header to the transport. When proxy authentication is on, that
header carries a proxy credential (see
[Inbound protections](#inbound-protections)).

An OpenAI-shaped request:

```bash
curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "local-fixture",
       "messages": [{"role": "user",
                     "content": "Call Avery Example at 555-0100."}]}'
```

A Messages-shaped request. `max_tokens` is required:

```bash
curl -s http://127.0.0.1:8787/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model": "local-fixture", "max_tokens": 256,
       "system": "The patient is Avery Example.",
       "messages": [{"role": "user",
                     "content": "Call Avery Example at 555-0100."}]}'
```

Both replies keep their own shape: a `chat.completion` object or a Messages
`message` object, with the synthetic name and number restored.

## What happens to a request

1. **Inbound checks.** The trusted host, optional authentication, body size,
   content type, request shape, message count and text length are checked
   before the detector runs. Every completion route needs exactly one
   `Content-Type: application/json` header, with optional parameters such as
   `charset=utf-8`. A missing, repeated or unsupported content type returns
   HTTP 415 with reason `unsupported_content_type` before the body is read.
2. **Redaction.** Every text value the shape allows goes through the
   detector, and each detected span becomes a placeholder such as
   `<<OPENMED_PHI_NAME_1A2B3C4D_000001>>`. The outbound tripwire scans the
   redacted text again and refuses the request if anything is left
   (`outbound_tripwire_detected`).
3. **Transport.** The transport receives the redacted request and value-free
   metadata: request id, model, stream flag, placeholder count, API shape and
   the number of thinking blocks passed through.
4. **Restoration.** Placeholders in the reply are restored only if this
   request created them. An unknown, duplicated or mangled placeholder rejects
   the reply with HTTP 502, or ends a stream with an error event.

## Feature guide

| Topic | OpenAI-shaped route | Messages-shaped route |
| --- | --- | --- |
| Streaming | `data:` chunks and a final `data: [DONE]`. See [Streaming](#streaming). | Named events, no `[DONE]`. See [Messages streaming](#messages-streaming). |
| Tool calls | Tool calls and tool messages are redacted like any other string value, including function names and arguments. | `tool_use` inputs are restored in responses. Request-side `tools`, `tool_use` and `tool_result` follow [Messages-shaped requests](#messages-shaped-requests). |
| Refused content | Content parts are not checked by type yet. Their string fields go through the text detector and are forwarded, so send text-only content. | Image, document and other blocks without a redaction rule are refused with `content_block_unsupported`. |
| Reasoning | `reasoning_content` and `reasoning` are restored or dropped. See [Reasoning and thinking](#reasoning-and-thinking). | Signed `thinking` blocks pass through untouched. See [Reasoning and thinking](#reasoning-and-thinking). |
| Placeholder scope | One request. A reply that repeats a placeholder from an earlier request is rejected. | Same, with reason `unknown_placeholder`. |
| Evidence | Every response carries `x-privacy-proxy: local` and `x-request-id`. | Same. |
| Limits | Request bytes, messages, text characters and stream time. See [Inbound protections](#inbound-protections). | Same limits. |
| Errors | One envelope with a fixed message and a `reason` code. See [Error codes](#error-codes). | Same envelope; streams end with an `error` event. |

The request id in `x-request-id` is a digest of the request body, or of a
valid `x-request-id` header the client sent, so a client can match a reply to
its request without the proxy storing anything. Evidence the proxy produces is
value-free: codes, counts and digests, never request or reply text. The proxy
does not attach a policy receipt to its responses yet; other OpenMed surfaces
use the value-free [policy receipt](../api/policy-receipts.md) envelope. The
proxy exposes no metrics endpoint. `GET /health` reports readiness and whether
a transport is configured, without calling a model.

Which model a request may reach, and whether it may leave the machine, is
decided by the operator's egress and routing policy, described in
[Service egress policy](../serving/egress-policy.md). Reason codes shared
across OpenMed surfaces are listed in
[Structured public errors](../api/errors.md); the proxy's own codes are in
[Error codes](#error-codes) below.

## Python API

Embed the proxy in a Python application when the transport is an on-device
model or other in-process code. `create_app` returns a FastAPI app. The
transport receives a copied, JSON-compatible request whose text values hold
placeholders. It also receives `request_id`, `stream` and `metadata` keyword
arguments when its signature accepts them. It may be synchronous or
asynchronous.

```python
from typing import Any

from openmed.service.privacy_proxy import create_app


def local_transport(payload: dict[str, Any], **_: Any) -> str:
    # Call an on-device model here. `payload` is already redacted.
    return "Reply from the local model."


app = create_app(transport=local_transport)
```

```bash
uvicorn my_proxy:app --host 127.0.0.1 --port 8787
```

The same app serves both request shapes. A transport may return plain text, a
`PrivacyGatewayTransportResponse`, or a mapping in the shape of the route it
serves (`choices` for chat completions, a Messages `message` for Messages).
The proxy builds a response of the right shape around plain text. For
streaming requests it may return a synchronous or asynchronous iterable of
text chunks or shape-specific chunks. An object with `complete` and `stream`
methods is also accepted, and `stream` is used for streaming requests. The
`metadata["api"]` value (`chat.completions` or `messages`) tells a shared
transport which shape it is serving.

The module-level `openmed.service.privacy_proxy.app` is import-safe, but has no
transport configured and therefore rejects completion requests with a
PHI-free `503` response. It never creates a network client. Inject an
explicitly local transport before serving requests.

## Streaming

Set `"stream": true` on a chat-completions request to receive standard
server-sent events. The transport may return text chunks, OpenAI-style chunk
mappings, or a synchronous or asynchronous iterable of either. Placeholder
tokens split across chunks are buffered until they can be restored; the
replacement map itself is never sent as an event. Messages-shaped streams use
named events instead; see [Messages streaming](#messages-streaming).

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
described in [REST authentication](../serving/authentication.md). The
chat-completions and Messages routes require the `pii:write` scope, the same
scope as `POST /privacy-gateway/complete`. They require credentials even when
`OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT=false`. To use other scopes, pass an
`auth_config` whose `route_scopes` already lists those routes.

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
| 400 | `privacy_proxy_invalid_request` | `invalid_json`, `messages_required`, `invalid_message`, `message_role_required`, `message_content_required`, `model_invalid`, `stream_invalid`, `request_id_invalid`, `reasoning_effort_invalid` |
| 413 | `privacy_proxy_limit_exceeded` | `message_count_exceeded`, `text_length_exceeded` |
| 400 | `privacy_proxy_redaction_failed` | `redaction_failed`, `outbound_tripwire_detected`, `placeholder_collision`, `thinking_block_contains_identifier` (Messages) and policy reasons |
| 502 | `privacy_proxy_transport_failed` | `transport_failed`, `transport_not_callable`, `invalid_transport_response`, `upstream_stream_error` (Messages streams) |
| 502 | `privacy_proxy_response_rejected` | `response_rejected`, `duplicate_placeholder`, `mangled_placeholder`, `invalid_stream_chunk` and restoration reasons |
| 502 | `privacy_proxy_error` | `privacy_proxy_error` (unexpected failure) |
| 503 | `privacy_proxy_not_configured` | `missing_transport` |
| Stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |

These checks cover inbound requests only. The transport you inject still
decides where redacted payloads go.

## Messages-shaped requests

Clients built on the Anthropic Messages API shape can point their base URL at
the proxy and use `POST /v1/messages` (or `POST /messages` when the base URL
already ends in `/v1`). The same content-type rules apply.

```json
{
  "model": "local-fixture",
  "max_tokens": 256,
  "system": "The patient is Avery Example.",
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "Call 555-0100."}]}
  ]
}
```

The proxy requires `model`, a positive integer `max_tokens`, and a non-empty
`messages` list with `user` and `assistant` roles. `content` and `system` may
be a string or a list of `text` blocks. The `system` text and every text block
go through the same detector, outbound tripwire and placeholder map as the
chat route. `model`, `role`, `type`, `stop_sequences` and numeric fields are
forwarded unchanged. Other string fields, such as `metadata`, are redacted the
same way as on the chat route. Transport metadata carries `"api": "messages"`.

Invalid requests return HTTP 400 with a stable `reason` such as
`max_tokens_invalid`, `messages_required` or `message_role_invalid`, and no
request text. Until their redaction rules exist, the route fails closed on
other content blocks (`content_block_unsupported`) and on top-level
`tools` or `tool_choice` (`tools_unsupported`), so a tool schema is never
rewritten by the detector. Signed `thinking` and `redacted_thinking` blocks
on `assistant` turns are accepted; see
[Reasoning and thinking](#reasoning-and-thinking). The message-count and text-length limits apply here too.
Inbound `x-api-key` and `Authorization` headers are never passed to the
transport.

### Messages responses

The proxy always answers a non-streaming Messages request with a Messages
`message` object, whatever the transport returns:

- A Messages-shaped mapping keeps its content blocks, `stop_reason`,
  `stop_sequence` and `usage`. Missing envelope fields get defaults.
- Plain text, a `PrivacyGatewayTransportResponse` or a chat-completions
  mapping becomes one `text` block. A chat `finish_reason` of `length` becomes
  `stop_reason: "max_tokens"`; anything else becomes `end_turn`.
- A proxy-built message gets a deterministic `msg_` id derived from the
  request digest. Its `usage` reports zero tokens, because the proxy does not
  count tokens for a plain-text transport.

```json
{
  "id": "msg_0f3c9a1b2d4e5f60718293a4",
  "type": "message",
  "role": "assistant",
  "model": "local-fixture",
  "content": [{"type": "text", "text": "Calling Avery Example at 555-0100."}],
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {"input_tokens": 0, "output_tokens": 0}
}
```

Placeholders are restored in `text` blocks and in the string leaves of
`tool_use` `input` objects, which stay JSON objects. Every other block type,
such as `thinking`, is returned exactly as the transport produced it. The
proxy restores only placeholders that its own redaction created for that
request. An unknown placeholder (`unknown_placeholder`), one used twice
(`duplicate_placeholder`) or a truncated or altered one (`mangled_placeholder`)
rejects the whole reply with HTTP 502 and no response text. A reply with no
usable Messages shape or text returns HTTP 502 with
`invalid_transport_response`.

### Messages streaming

With `"stream": true` the Messages route answers with the Messages
server-sent event protocol: named `event:` lines followed by one `data:` line
each, and no `[DONE]` sentinel.

```text
event: message_start
data: {"type":"message_start","message":{"id":"msg_0f3c9a1b2d4e5f60718293a4","type":"message","role":"assistant","model":"local-fixture","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Calling Avery Example"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":0}}

event: message_stop
data: {"type":"message_stop"}
```

The transport may yield any of these:

- Named server-sent event text from a Messages upstream, split anywhere,
  including inside a UTF-8 character.
- Parsed event mappings such as `{"type": "content_block_delta", ...}`.
- Plain text chunks from a local model. The proxy adds `message_start`, one
  text block, `message_delta` and `message_stop`.
- One complete Messages `message`, which is restored and replayed as events.

Each text block has its own buffer. A placeholder split across `text_delta`
events is held back until it is complete and then restored, so no partial
placeholder reaches the client. `input_json_delta` fragments of a `tool_use`
block are held until `content_block_stop`. They are then parsed, their string
leaves are restored, and the input is sent as one `input_json_delta`. Other
block types and delta types, and event types the proxy does not know, pass
through unchanged. `ping` events are forwarded. A stream that ends without
`message_stop` is closed with the missing `content_block_stop`,
`message_delta` and `message_stop` events.

A failure ends the stream with one `error` event. The event carries the
proxy's error code and reason only, never response or upstream text:

```text
event: error
data: {"type":"error","error":{"code":"privacy_proxy_transport_failed","message":"Privacy proxy request failed","details":{"reason":"transport_failed"}}}
```

Stream reasons are `transport_failed` (the transport raised mid-stream),
`upstream_stream_error` (the upstream sent its own `error` event, whose text is
dropped), `invalid_stream_chunk` (a malformed or out-of-order event, or
`tool_use` input that is not a JSON object), `unknown_placeholder`,
`duplicate_placeholder`, `mangled_placeholder`, `restoration_limit_exceeded`
(a `tool_use` input longer than 4,194,304 characters) and `stream_duration_exceeded`.
The response status is already `200` by then, so clients must read the error
event. Chat-completions streaming is unchanged.

## Reasoning and thinking

The proxy never creates, edits or summarizes model reasoning. It follows one
rule per API shape, because the two shapes protect reasoning differently.

**Messages `thinking` blocks are signed, so they pass through untouched.** The
upstream signs each `thinking` block over the text it produced, and it only
ever saw redacted text, so a genuine block holds placeholders rather than
identifiers. Rewriting the text would invalidate the signature and break
multi-turn tool use. So the proxy:

- accepts `thinking` (with string `thinking` and `signature`) and
  `redacted_thinking` (with string `data`) blocks on `assistant` turns only,
  and refuses them elsewhere with `content_block_unsupported`;
- forwards them byte-identical, never redacting them or restoring
  placeholders inside them, in requests, responses and streams
  (`thinking_delta` and `signature_delta` events pass through as they arrive),
  so clients see placeholders inside thinking;
- runs the outbound tripwire over a client-supplied `thinking` text and
  refuses the request with HTTP 400 `thinking_block_contains_identifier`
  instead of editing it;
- treats `redacted_thinking.data` as opaque and never decodes or scans it.

The top-level `thinking` request setting, such as
`{"type": "enabled", "budget_tokens": 1024}`, is forwarded unchanged like
`model`. It may hold only lowercase tokens and numbers; anything else returns
`thinking_invalid`.

Placeholders are request-scoped, so a placeholder inside an earlier turn's
thinking block does not match the new placeholders of a later turn. The
upstream sees both, and a later reply that repeats an earlier turn's
placeholder in a `text` block is rejected as `unknown_placeholder`.

**OpenAI-compatible reasoning fields carry no signature, so they can be
restored.** Some OpenAI-compatible servers return unsigned reasoning text in
`reasoning_content` or `reasoning` next to `content`. The `reasoning_fields`
argument of `create_app` chooses how the chat route treats them:

| Mode | Responses | Requests |
| --- | --- | --- |
| `restore` (default) | Placeholders are restored like `content`. Streams keep one buffer per choice and field, so a placeholder split across deltas is restored once. | Assistant messages are redacted like `content`. |
| `drop` | The fields are removed from each choice before restoration, and a stream chunk left empty is skipped. | The fields are removed from assistant messages before redaction and are never sent upstream. |

```python
app = create_app(transport=local_transport, reasoning_fields="drop")
```

`reasoning_effort` is forwarded unchanged like `model` and must be a lowercase
token such as `"low"` or `"high"`; anything else returns
`reasoning_effort_invalid`.

Thinking and reasoning text never enters proxy error bodies or stream error
events. The proxy records only the number of thinking blocks it passed
through, as `thinking_block_count` on the prepared request and in transport
metadata.

## Scope and limits

- The proxy is a privacy boundary, not a compliance certification or a
  clinical decision system. It does not replace a deployment's own risk
  assessment, access control or audit.
- Detection is statistical. The outbound tripwire is a second check, not a
  guarantee. Validate recall on synthetic data that looks like your traffic.
- The transport you configure decides where redacted requests go. The proxy
  checks what it sends, not where the transport sends it.
- Placeholders are request-scoped, and the proxy never creates, edits or
  summarizes model output beyond restoring its own placeholders.
- Use synthetic fixtures in development. Do not send real patient data to a
  proxy whose transport and policy you have not reviewed.
