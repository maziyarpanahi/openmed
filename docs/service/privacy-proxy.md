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

## Supported message content

On the chat routes, the proxy redacts text only. A message's `content` must be a string, `null`
(for example on an assistant turn that only has `tool_calls`), or a list of
content parts with these types:

| Role | Accepted part types |
| --- | --- |
| `assistant` (exact, lowercase) | `text`, `refusal` |
| Any other role | `text` |

A `text` part must hold a string `text` and a `refusal` part a string
`refusal`. Neither may also carry an `image_url`, `input_audio` or `file`
key.

Any other part refuses the whole request with HTTP 400 and the reason
`unsupported_content_part`. This includes `image_url`, `input_audio` and
`file` parts, the Responses API's `input_text` and `output_text`, unknown
types, and parts that are not objects or have no string `type`. The proxy does
not strip the part or forward the rest of the request. It checks every message
before the extractor, the tripwire or the transport runs, so text earlier in
the request is never redacted or sent when a later part is refused.

```json
{
  "error": {
    "code": "privacy_proxy_invalid_request",
    "message": "Privacy proxy request failed",
    "details": {
      "reason": "unsupported_content_part",
      "part_type": "image_url",
      "message_index": 1
    }
  }
}
```

`message_index` is the zero-based position of the first refused message in
`messages`. `part_type` is `refusal`, `image_url`, `input_audio` or `file`
when the part used one of those types. Any other string type is reported as
`unknown`. A missing or non-string type, a part that is not an object, and a
`text` or `refusal` part that breaks the rule above are reported as `invalid`.
The error never contains the part's data or the caller's own `type` value.
`PrivacyProxy.prepare()` raises `PrivacyProxyRequestError` with the same
`reason_code`, `part_type` and `message_index`. A `content` value that is
neither a string, `null` nor a list, such as a single part object, gets
`message_content_invalid` instead.

This route never forwards an image, audio or file part, even one that was
redacted beforehand, so clients must remove those parts. To include what a
file or recording says, send it as text in a `text` part, which the proxy
redacts like any other text. The message-count and text-length limits and the
`X-Request-ID` check run first, so a request whose media pushes it over
`max_text_chars` gets `413 text_length_exceeded` rather than this 400.
Redacting media through the multimodal pipeline is not part of this route.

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

## Tool calls

The proxy keeps OpenAI tool-call metadata as a protocol boundary rather than
free text. Function `name` values under `tools`, `tool_calls` and legacy
`function_call`, plus call `id` and `tool_call_id`, are forwarded byte for
byte so calls remain linked to their results. This exception applies only
at the corresponding positions in the top-level tools list and message
list. Matching keys inside metadata or tool arguments go through redaction.
Values inside
`function.arguments` are not: the field must contain a JSON string. The proxy
parses it, redacts every string leaf, and writes the result back as compact,
deterministically ordered JSON. Missing, non-string, malformed or
NaN-bearing arguments are rejected before the transport with HTTP 400 and
reason `tool_arguments_invalid`; the response does not echo the argument
value.

For non-streaming responses, tool-call arguments are restored structurally
rather than with raw text substitution, so quotes, backslashes and other JSON
escapes remain valid. An invalid transport response fails closed with HTTP
502 and the same reason.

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
across every text value it would redact, then the `X-Request-ID` header, then
the content-part types, before the request body is serialized to derive a
request ID. All of these run before the extractor or the transport is called.
Streaming responses also have a wall-clock bound.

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

Each route answers errors in the shape its client SDK parses, so an SDK
raises its typed error with the refusal reason instead of a parse failure.
The status code is the same on every route, the message is fixed, and no
error carries request text, placeholders or the replacement map.

The chat-completions routes use the OpenAI error shape. It keeps the 4.x
OpenMed fields `code`, `message` and `details`, so existing clients that read
`error.details.reason` keep working:

```json
{
  "error": {
    "message": "Privacy proxy request failed",
    "type": "invalid_request_error",
    "param": null,
    "code": "privacy_proxy_invalid_request",
    "openmed_reason": "stream_invalid",
    "details": {"reason": "stream_invalid"}
  }
}
```

The Messages routes use the Messages error shape, with the OpenMed code and
reason under namespaced keys:

```json
{
  "type": "error",
  "error": {
    "type": "invalid_request_error",
    "message": "Privacy proxy request failed",
    "openmed_code": "privacy_proxy_invalid_request",
    "openmed_reason": "max_tokens_invalid"
  }
}
```

Read `openmed_reason` for the stable reason code. The error `type` follows
the status code:

| Status | OpenAI `type` (chat routes) | Messages `type` (`/v1/messages`) |
| --- | --- | --- |
| 400, 408, 415 | `invalid_request_error` | `invalid_request_error` |
| 401 | `authentication_error` | `authentication_error` |
| 403 | `permission_error` | `permission_error` |
| 413 | `invalid_request_error` | `request_too_large` |
| 429 | `rate_limit_error` | `rate_limit_error` |
| 502, 503 | `server_error` | `api_error` |
| 504 | `server_error` | `timeout_error` |

Host, authentication and body-size rejections happen before routing, in the
shared service envelope. On these four routes the proxy re-renders them in
the route's shape, keeping their status and headers such as
`WWW-Authenticate` and `Retry-After`. Their `openmed_reason` is the shared
error code, for example `authentication_required` or
`request_size_exceeded`. `GET /health` and unknown paths are not changed.

Errors raised after a stream has started use the same shapes. A chat stream
ends with a `data:` event holding the OpenAI-shaped error. The Messages route
does not stream yet; `messages_stream_error_event` in
`openmed.service.privacy_proxy.messages` builds the `event: error` frame,
with the Messages-shaped error as its data, that a Messages stream ends with.

| Status | Code | Reasons |
| --- | --- | --- |
| 400 | `bad_request` | Untrusted `Host` header (shared service envelope) |
| 401 / 403 / 429 | `authentication_required`, `invalid_credentials`, `forbidden`, `auth_rate_limited` | Shared service auth envelope |
| 413 | `request_size_exceeded` | Body over the byte limit (shared operational-limit envelope) |
| 400 | `privacy_proxy_invalid_request` | `invalid_json`, `messages_required`, `invalid_message`, `message_role_required`, `message_content_required`, `message_content_invalid`, `unsupported_content_part`, `model_invalid`, `stream_invalid`, `request_id_invalid`, `tool_arguments_invalid` |
| 413 | `privacy_proxy_limit_exceeded` | `message_count_exceeded`, `text_length_exceeded` |
| 400 | `privacy_proxy_redaction_failed` | `redaction_failed`, `outbound_tripwire_detected`, `placeholder_collision` and policy reasons |
| 502 | `privacy_proxy_transport_failed` | `transport_failed`, `transport_not_callable`, `invalid_transport_response`, and the Messages upstream reasons listed under [Messages API upstream](#messages-api-upstream) |
| 502 | `privacy_proxy_response_rejected` | `response_rejected`, `duplicate_placeholder`, `mangled_placeholder`, `invalid_stream_chunk`, `tool_arguments_invalid` and restoration reasons |
| 502 | `privacy_proxy_error` | `privacy_proxy_error` (unexpected failure) |
| 503 | `privacy_proxy_not_configured` | `missing_transport`, `upstream_credential_unavailable` |
| 503 | `privacy_proxy_upstream_denied` | `egress_denied` (egress policy refused the upstream call) |
| 504 or stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |
| 504 | `privacy_proxy_upstream_timeout` | `upstream_timeout` |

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
chat route. Extra text-block fields such as `citations` are not forwarded
verbatim: their string leaves are redacted, except under `model`, `role` and
`type` keys. `model`, `role`, `type`, `stop_sequences` and numeric fields are
forwarded unchanged. Other string fields, such as `metadata`, are redacted the
same way as on the chat route. Transport metadata carries `"api": "messages"`.

### Tool calls and tool results

Message `content` lists may also carry the tool traffic of an agent loop.
Tool results are where fetched records usually enter a conversation, so both
block types are redacted before the transport is called:

- `tool_use` blocks keep `type`, `id` and `name` byte for byte. Every string
  leaf of `input` is redacted, whatever its key, including keys named
  `type` or `role`. Numbers, booleans, `null` and object keys are unchanged.
- `tool_result` blocks keep `type`, `tool_use_id` and `is_error` byte for
  byte, so the link to the matching `tool_use` survives redaction. String
  `content` and the `text` of each text block in a `content` list are
  redacted. A `tool_result` without `content` is forwarded as is.
- Other fields on a tool block follow the shared rule: string leaves are
  redacted, except under `model`, `role` and `type` keys.

```json
[
  {"role": "assistant", "content": [
    {"type": "tool_use", "id": "toolu_01", "name": "lookup_chart",
     "input": {"patient": "Avery Example"}}
  ]},
  {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "toolu_01",
     "content": "Avery Example, record MRN-0042."}
  ]}
]
```

The Messages routes reject images, documents and other unsupported parts
with HTTP 400 and `openmed_reason` set to `unsupported_content_part`. This
also applies to non-text blocks inside a `tool_result`. The proxy checks
the entire request before the first extractor or transport call.
`error.details` gives the zero-based message index and a fixed part type
such as `image`, `document`, `unknown` or `invalid`. It never echoes part data. Tool blocks are not
accepted in `system`. A `tool_use` without a non-empty `id` and `name` or an
object `input` returns `tool_use_invalid`; a `tool_result` without a
non-empty `tool_use_id`, with a non-boolean `is_error`, or with `content`
that is neither a string nor a list returns `tool_result_invalid`. The
text-length limit counts every string the proxy sends to the detector,
including tool-input text under `type` keys.

Invalid requests return HTTP 400 with a stable `reason` such as
`max_tokens_invalid`, `messages_required` or `message_role_invalid`, and no
request text. Until their redaction rules exist, the route fails closed on
non-text system blocks (`content_block_unsupported`), on
`"stream": true` (`stream_unsupported`) and on top-level `tools` or
`tool_choice` (`tools_unsupported`), so a tool schema is never rewritten by
the detector. The message-count and text-length limits apply here too.
Inbound `x-api-key` and `Authorization` headers are never passed to the
transport.

A transport may return a Messages-shaped mapping, which is restored and
returned as-is, or plain text, which is wrapped in a minimal `message`
response with one text block.

## Messages API upstream

`MessagesUpstream` in `openmed.service.privacy_proxy.messages_upstream` is a
transport that sends the redacted Messages request to a Messages API
endpoint. It is opt-in: the proxy never builds one on its own, and it has no
default endpoint.

```python
from openmed.service.privacy_proxy import create_app
from openmed.service.privacy_proxy.messages_upstream import MessagesUpstream

upstream = MessagesUpstream(
    "https://llm.example.org",
    credential_file="/run/secrets/messages_api_key",
    anthropic_version="2023-06-01",
)
app = create_app(transport=upstream)
```

The base URL is the one Messages API clients use, without `/v1`; requests go
to `<base_url>/v1/messages`. Each call runs in this order:

1. The service egress policy decides the call first, with purpose
   `privacy_gateway`, data class `deidentified_text` and credential class
   `header`. A denial returns HTTP 503 with code
   `privacy_proxy_upstream_denied` and reason `egress_denied`. No request is
   built, the key file is not read and no connection is opened.
2. The API key is read from the mounted secret file on every call, so a
   rotated key needs no restart, and sent as `x-api-key`. The
   `anthropic-version` header is the one pinned on the upstream. The client's
   own key, version and other headers are never forwarded.
3. The redacted body is serialized unchanged and checked against the rule's
   byte budget.
4. The request goes through the egress client, which connects only to checked
   addresses, ignores proxy environment settings and never follows redirects.

The egress policy needs a rule for the endpoint that allows credentials, for
example:

```json
[{"purposes": ["privacy_gateway"], "destination": "https://llm.example.org",
  "allow_credentials": true}]
```

See [Service egress policy](../serving/egress-policy.md) for modes and rule
fields. Pin the version your requests are written for: newer API versions
can reject fields older ones accepted (for example, `2026-10-21` rejects
`temperature`, `top_p` and `top_k`).

A streamed response is read as named server-sent events (`message_start`,
`content_block_start`, `content_block_delta`, `content_block_stop`,
`message_delta`, `message_stop`, `ping`). Each event is handed on as soon as
it is complete, as its decoded object, so the proxy's restorer sees events in
upstream order. An upstream `error` event ends the stream with
`upstream_stream_error`; its text is not forwarded. The Messages route itself
does not accept `"stream": true` yet.

Upstream failures return HTTP 502 with code `privacy_proxy_transport_failed`
and one of these reasons: `upstream_redirect_refused`,
`upstream_unauthorized` (401 or 403), `upstream_rate_limited` (429),
`upstream_client_error`, `upstream_server_error` (5xx, including 529),
`upstream_unreachable`, `upstream_invalid_response`,
`upstream_response_too_large`, `upstream_stream_error`,
`upstream_request_invalid`, `upstream_api_unsupported` (a chat-completions
request sent to this upstream) or `upstream_failed`. Missing or unsafe key
files return 503 `privacy_proxy_not_configured` with
`upstream_credential_unavailable`; timeouts return 504
`privacy_proxy_upstream_timeout`. Upstream error bodies are never read or
forwarded, since they can echo request text. Errors and logs carry reason
codes and a SHA-256 digest of the base URL only; the HTTP client's own
request logs are suppressed during upstream calls.

## Verifying what leaves the proxy

`tests/unit/service/privacy_proxy/test_egress_sentinels.py` plants a
synthetic sentinel corpus (names, a record number, a phone number, an email
address, a date and a secret) in every request location of both API shapes:
system prompts, user text, multi-part text, tool-call arguments and
`tool_use` inputs, tool results, earlier turns, request metadata, inbound
headers and streaming requests. It captures everything the upstream receives,
through an injected transport and through `httpx.MockTransport` behind the
Messages API upstream (URL, headers and body), and fails if any sentinel
appears, compared case-folded and with whitespace collapsed or removed. JSON
held in strings, such as tool-call arguments, is decoded and searched too.
Failures name the location path and sentinel id, never the value. The suite
runs offline and refuses real socket connections.

Tool-call and tool-use identifiers (`id`, `tool_call_id`, `tool_use_id`) and
function and tool names are forwarded byte for byte so that calls and results
stay linked. Do not put identifiers in them.

This is a privacy boundary, not a compliance certification or a clinical
decision system. Use synthetic fixtures in development and validate residual
risk for the deployment context.
