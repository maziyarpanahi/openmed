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

## Responses API

`POST /v1/responses` and `POST /responses` accept the non-streaming OpenAI
Responses request shape, which current OpenAI SDKs and agent frameworks call
by default. Text goes through the same detector, tripwire and request-scoped
placeholder map as the chat route:

- `input` as a string, or a list of items: messages (string content, or
  `input_text` and `output_text` parts, plus `refusal` parts on assistant
  turns), `function_call` arguments and `function_call_output` outputs;
- `instructions`;
- other free-form string fields, such as `metadata` and `user`.

`tools`, `tool_choice` and `text` (including `text.format` JSON schemas) are
the contract the model must follow, so they are forwarded unredacted. They
are scanned first, and an identifier found there refuses the request with
`tool_definition_contains_identifier`. Item types, roles, call ids, function
names and settings such as `reasoning`, `include` and `store` are forwarded
unchanged.

The transport receives `metadata["api"] == "responses"`.
`OpenAICompatibleUpstream` posts these requests to `<base_url>/responses`.
The proxy restores placeholders in the returned `output` items, including
function-call arguments. Echoed request fields such as `instructions` and
`metadata` are returned with the client's own values. A transport that
returns plain text or a chat completion gets one assistant `message` item.
Each response carries a [policy receipt](#policy-receipts).

These requests are refused with HTTP 400 `privacy_proxy_invalid_request`
before the extractor or the transport runs:

| Reason | Request |
| --- | --- |
| `unsupported_content_part` | An image, audio, file or other non-text part, in a message or a function-call output |
| `unsupported_input_item` | An item other than a message, `function_call` or `function_call_output`, such as `reasoning` or `item_reference` |
| `invalid_input_item` | A malformed item, for example a function call without `arguments` |
| `stream_unsupported` | `"stream": true` |
| `previous_response_unsupported` | `previous_response_id` |
| `conversation_unsupported` | `conversation` |
| `background_unsupported` | `"background": true` |
| `prompt_template_unsupported` | A stored `prompt` template |
| `tool_definition_contains_identifier` | An identifier in `tools`, `tool_choice` or `text` |
| `input_required`, `instructions_invalid`, `message_role_invalid`, `message_content_required`, `message_content_invalid`, `model_invalid`, `stream_invalid` | Shape errors |

Streaming and server-side conversation state (`previous_response_id`,
`conversation`) are planned follow-ups. Both need the provider to hold
context that the proxy cannot restore locally, so they stay refused until
that state is handled.

## Embeddings

`POST /v1/embeddings` and `POST /embeddings` accept `input` as one string or
a list of strings. Each input is redacted on its own with the configured
policy and tripwire, and only the redacted text reaches the transport. A
string input is forwarded as a string, a list as a list. `model`,
`encoding_format` and `dimensions` are forwarded unchanged; other string
fields, such as `user`, are redacted. If any input fails redaction or the
tripwire, the whole batch is refused.

The transport receives `metadata["api"] == "embeddings"`, and
`OpenAICompatibleUpstream` posts these requests to `<base_url>/embeddings`.
The vectors come back unchanged, as float lists or base64 strings. Nothing
is restored, because the response holds no text. A local transport may
return a bare list of vectors, which the proxy wraps into the OpenAI list
shape. The transport must return one non-empty, finite vector per input;
anything else fails with `502 privacy_proxy_transport_failed` and reason
`invalid_transport_response`. Each response carries a
[policy receipt](#policy-receipts) with `inputs` and `vectors` counts.

These requests are refused with HTTP 400 `privacy_proxy_invalid_request`
before the extractor or the transport runs:

| Reason | Request |
| --- | --- |
| `token_input_unsupported` | A token array, or a list of token arrays. Token IDs cannot be redacted, so send text. |
| `input_required` | No input, an empty list, or an empty string |
| `input_invalid` | Anything other than a string or a list of strings |
| `model_invalid` | An empty or non-string `model` |

The number of inputs counts against `OPENMED_PRIVACY_PROXY_MAX_MESSAGES`,
and their characters against `OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS`.

Vectors of redacted text differ from vectors of the raw text. Identifiers
are replaced by placeholders before embedding, and the same identifier gets a
different placeholder in each input and each request. Documents and queries
therefore never share an identifier token: retrieval by a name or record
number does not work through the proxy, while retrieval by the remaining
clinical content does. Build an index and query it through the same proxy
policy and redaction model, and do not mix its vectors with vectors of
unredacted text.

## Policy receipts

The Responses and embeddings routes return a value-free
[`PolicyReceipt`](../api/policy-receipts.md) as the top-level
`openmed_receipt` member, and its digest in the `x-openmed-receipt-id`
header. The receipt records:

- `receipt_type` `privacy_proxy.<api>` and the `api` label;
- the redaction policy (`policy_id` `privacy_proxy.<policy name>` and a
  digest of its settings) and a digest of the redaction model name;
- counts: `text_units` sent through the redactor, `placeholders_sent` to the
  transport, `placeholders_restored` in the response (Responses only), and
  `inputs` and `vectors` for embeddings;
- a digest of the request id, the transport type, and for an upstream its
  `endpoint_hash`.

It never holds text, placeholders, the replacement map, URLs or credentials.
Receipts are unsigned by default; `privacy_proxy_receipt()` in
`openmed.service.privacy_proxy.receipts` signs one when given an active
`SigningKey`.

## Remote upstreams

To send redacted requests to a remote OpenAI-compatible provider, pass an
`OpenAICompatibleUpstream` as the transport. Nothing remote is configured by
default, and the proxy never builds an upstream on its own.

```python
from openmed.service.privacy_proxy import create_app
from openmed.service.privacy_proxy.upstreams import OpenAICompatibleUpstream

upstream = OpenAICompatibleUpstream(
    "https://llm.example.org/v1",
    credential_file="/run/secrets/upstream_api_key",
)
app = create_app(transport=upstream)
```

The upstream posts the redacted request body unchanged to
`<base_url>/chat/completions`, or to `<base_url>/responses` and
`<base_url>/embeddings` for the [Responses](#responses-api) and
[embeddings](#embeddings) routes. It sends the credential as
`Authorization: Bearer <key>`. With `"stream": true` it reads the provider's
server-sent events, one JSON chunk per `data:` line, and the proxy restores
them as usual. Each call runs in this order:

1. **Egress decision.** The [service egress policy](../serving/egress-policy.md)
   must allow the provider origin for the `privacy_gateway` purpose. A denial
   returns `503 privacy_proxy_not_configured` with reason `egress_denied`.
   It happens before the credential is read or the body is serialized, so no
   socket is opened.
2. **Credential.** The key is read from the mounted secret file on every
   call, so a rotated secret takes effect without a restart. The file is also
   checked when the upstream is created. Under the production profile, a file
   that other users can read is refused, the same rule as other
   [mounted secret files](../security/key-management.md#service-credentials-from-mounted-secret-files).
   Headers from the inbound request, such as a client's own `Authorization`,
   are never forwarded.
   Leave `credential_file` unset for a local server that needs no key.
3. **Body budget.** The serialized body must fit the egress rule's
   `max_request_bytes`.
4. **Send.** The client never follows redirects, ignores proxy and `.netrc`
   environment settings, and connects only to addresses the policy checked. A
   redirect response is refused with `upstream_redirect_refused`.

Allow the provider with an egress rule that permits credentials. The
production profile denies any destination without a rule.

```bash
OPENMED_EGRESS_RULES='[{"purposes": ["privacy_gateway"], "destination": "https://llm.example.org", "allow_credentials": true}]'
```

`timeout` (default 60 seconds) bounds each read, write and pool wait and must
fit the rule's `max_timeout_seconds`. `connect_timeout` defaults to 10
seconds. A non-streaming response larger than `max_response_bytes` (16 MiB)
or a stream event larger than `max_event_bytes` (1 MiB) is refused.

Upstream errors carry a reason code only. The provider URL, the credential,
the request body and the provider's own error body never appear in proxy
responses, exceptions or logs. HTTPX request logging is suppressed while an
upstream call runs. The only provider reference the upstream records is
`upstream.endpoint_hash`, the SHA-256 digest of the base URL, also returned
by `upstream.audit_metadata()`.

`EgressCheckedUpstream` holds these guarantees for every provider shape. A
provider subclass sets `api_paths`, implements `credential_headers()` and may
override `stream_item()` for its stream events.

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
completion, Responses and embeddings routes require the `pii:write` scope, the same scope
as `POST /privacy-gateway/complete`. They require credentials even when
`OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT=false`. To use other scopes, pass an
`auth_config` whose `route_scopes` already lists the routes.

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
| 400 | `privacy_proxy_invalid_request` | `invalid_json`, `messages_required`, `invalid_message`, `message_role_required`, `message_content_required`, `model_invalid`, `stream_invalid`, `request_id_invalid`; also the reasons in [Responses API](#responses-api) and [Embeddings](#embeddings) |
| 413 | `privacy_proxy_limit_exceeded` | `message_count_exceeded`, `text_length_exceeded` |
| 400 | `privacy_proxy_redaction_failed` | `redaction_failed`, `outbound_tripwire_detected`, `placeholder_collision` and policy reasons |
| 502 | `privacy_proxy_transport_failed` | `transport_failed`, `transport_not_callable`, `invalid_transport_response`; for upstreams `upstream_redirect_refused`, `upstream_unauthorized`, `upstream_rate_limited`, `upstream_client_error`, `upstream_server_error`, `upstream_unexpected_status`, `upstream_unreachable`, `upstream_invalid_response`, `upstream_response_too_large`, `upstream_request_invalid`, `upstream_api_unsupported` |
| 502 | `privacy_proxy_response_rejected` | `response_rejected`, `duplicate_placeholder`, `mangled_placeholder`, `invalid_stream_chunk` and restoration reasons |
| 502 | `privacy_proxy_error` | `privacy_proxy_error` (unexpected failure) |
| 503 | `privacy_proxy_not_configured` | `missing_transport`; for upstreams `egress_denied`, `upstream_credential_unavailable` |
| 504 | `privacy_proxy_timeout` | `upstream_timeout` (upstreams) |
| Stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |

These checks cover inbound requests only. The transport you inject still
decides where redacted payloads go; use an upstream from
[Remote upstreams](#remote-upstreams) to put remote calls under the egress
policy.

This is a privacy boundary, not a compliance certification or a clinical
decision system. Use synthetic fixtures in development and validate residual
risk for the deployment context.
