# Local privacy proxy

The privacy proxy is a local HTTP endpoint for applications that already call
a language model. It accepts two request shapes:

- **OpenAI-shaped** chat completions at `POST /v1/chat/completions`.
- **Messages-shaped** requests, the Anthropic Messages API shape, at
  `POST /v1/messages`.

A runnable, network-free walkthrough using an in-process echo transport is
available in
[`examples/privacy_proxy_echo.py`](https://github.com/maziyarpanahi/openmed/blob/master/examples/privacy_proxy_echo.py).

The proxy exposes both `POST /v1/chat/completions` and
`POST /chat/completions`. Both routes require a single
`Content-Type: application/json` header and accept parameters such as
`charset=utf-8`. A missing, repeated, or unsupported content type returns
HTTP 415 with the reason `unsupported_content_type` before the proxy reads
the request body.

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

## Supported message content

On the chat routes, the proxy redacts text only. A message's `content` must be a string, `null`
(for example on an assistant turn that only has `tool_calls`), or a list of
content parts with these types:

| Role | Accepted part types |
| --- | --- |
| `assistant` (exact, lowercase) | `text`, `refusal` |
| Any other role | `text` |

A `text` part must hold a string `text` and a `refusal` part a string
`refusal`. Both reject media fields such as `image_url`, `input_audio`,
`file`, `image`, `document` and `source`.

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
    "type": "invalid_request_error",
    "param": null,
    "openmed_reason": "unsupported_content_part",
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
`messages`. `part_type` can be `refusal`, `image_url`, `input_audio`, `file`,
`image` or `document`. Other unsupported string types are reported as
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

Without writing code, describe the proxy in a
[configuration file](#configuration-file) and start it with
[`openmed proxy serve`](#command-line).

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

## Model routing

Every completion request is resolved to a model-router decision before any
transport is called. The decision uses the `proxy` surface, the task named by
the `x-openmed-task` header (`chat` when the header is absent), the request's
`model` field as the model alias, and the `redacted_text` data class, because
only the redacted payload leaves the proxy. Routing happens after the outbound
tripwire has passed on every redacted text leaf, so the decision may pick a
`private_network` or `public_internet` provider. See the
[model router guide](model-router.md) for egress classes, example tables and
every reason code, and
[egress policy](../serving/egress-policy.md#model-routes-and-route-decisions)
for the route-table format.

Pass a route table and one upstream transport per provider id. Two models can
then reach two different providers:

```python
from typing import Any

from openmed.service.model_router import RouteTable
from openmed.service.privacy_proxy import create_app


def small_transport(payload: dict[str, Any], **_: Any) -> str:
    ...  # Call an on-device model with the redacted payload.


def lab_gpu_transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
    ...  # Post the redacted payload to the lab GPU server.


table = RouteTable.from_mapping(
    {
        "providers": [
            {
                "provider_id": "local-small",
                "api_shape": "openmed_local",
                "egress_class": "local_only",
            },
            {
                "provider_id": "lab-gpu",
                "api_shape": "openai_chat",
                "egress_class": "private_network",
                "endpoint": "http://10.0.0.7:8000/v1/chat/completions",
            },
        ],
        "routes": [
            {
                "route_id": "small-chat",
                "surface": "proxy",
                "tasks": ["chat"],
                "models": ["small"],
                "providers": ["local-small"],
                "data_class": "redacted_text",
            },
            {
                "route_id": "large-chat",
                "surface": "proxy",
                "tasks": ["chat"],
                "models": ["large"],
                "providers": ["lab-gpu"],
                "data_class": "redacted_text",
            },
        ],
    }
)
app = create_app(
    route_table=table,
    upstreams={"local-small": small_transport, "lab-gpu": lab_gpu_transport},
)
```

A request is refused before any transport call when the router denies it or
cannot serve it. The response is `503 privacy_proxy_not_configured` with one
of these reasons, and never echoes the model alias or message text:

| Reason | Meaning |
| --- | --- |
| `no_route` | No route serves the request's model alias. |
| `task_not_allowed` | The `x-openmed-task` value is outside the task vocabulary, or no route for the alias lists it. |
| `data_class_not_allowed` | A route serves the alias but does not accept redacted text. |
| `offline_mode` | `OPENMED_OFFLINE` is on and the route's provider is not `local_only` or `loopback`. |
| `no_eligible_fallback` | The route's first provider has an open circuit and no listed fallback is available without a broader egress class. |
| `invalid_context` | The model alias is malformed for the router. |
| `api_shape_unsupported` | The routed provider does not speak `openai_chat` or `openmed_local`. |
| `provider_transport_missing` | No upstream transport is bound to the routed provider. |
| `route_audit_unavailable` | An audit sink is configured and the decision could not be recorded on it. |

Pass `create_app(resilience=ResilienceManager(...))` with a route table to
run every upstream call through a circuit breaker per provider. Each call is
checked against the breaker and its outcome recorded, and it is never
retried. When a route's first provider has an open circuit, the next listed
provider whose egress class is no broader serves the request, and the
decision carries `fallback_selected`.

`create_app(transport=...)` without a route table keeps working: the injected
transport becomes the `local_only` provider `injected-transport`, with one
route that serves every model alias. `transport` and `route_table` are
mutually exclusive, and every `upstreams` key must be a declared provider.

The Responses and embeddings routes are routed the same way as chat
completions, with the request's `model` and the `x-openmed-task` header
(`chat` without it), and are refused with the same reasons before any
transport call.

`PrivacyProxy.route(prepared)` returns the decision and its transport, and
`PrivacyProxy.call(prepared, routed=...)` calls that transport without
resolving again. `decision.to_safe_dict()` holds the outcome, reason code,
route id, provider id, egress class and table digest, never request content.

### Route decisions on the audit chain

Pass `create_app(audit_sink=...)` to record every routing decision, allowed
or denied, on a [tamper-evident audit chain](../security/tamper-evident-audit-log.md).
The sink is an `openmed.core.audit_chain.AuditChain`, an
`openmed.compliance.audit_chain.CoreAuditSink`, or any object with an
`append_event(event_type, payload)` method. Each decision appends one
`model_route.decision` event:

| Field | Value |
| --- | --- |
| `surface`, `task`, `data_class` | The route context. A task outside the task vocabulary is recorded as `null`. |
| `outcome`, `reason_code` | `allow` or `deny`, and the router's reason code. |
| `refusal_code` | For an allowed decision the proxy still refuses: `api_shape_unsupported` or `provider_transport_missing`. Otherwise `null`. |
| `route_id`, `provider_id`, `egress_class` | The route and provider the decision names, or `null` for a denial. |
| `fallback_reason`, `fallback_from` | Set when a fallback provider serves the request. |
| `table_digest` | Digest of the route table that decided. |
| `request_digest` | Domain-separated digest of the request id, never the id itself. |
| `timestamp` | UTC time to the second. |

The event never holds the model alias, the endpoint, the credential file or
any request text, and the chain refuses any other field. A denied request is
recorded before the `503` is returned. An allowed decision that cannot be
recorded is refused with `route_audit_unavailable` before any transport is
called. Without an audit sink nothing is recorded; the proxy keeps no
in-memory chain of its own.

## Policy receipts

Every successful chat completion carries a value-free
[policy receipt](../api/policy-receipts.md#policyreceipt) of type
`privacy_proxy.chat_completion`:

- JSON responses have a top-level `openmed_receipt` object next to `choices`.
- Streams end with one extra chunk immediately before `data: [DONE]`. It
  has the stream's `id`, `created` and `model`, an empty `choices` list and
  the receipt under `openmed_receipt`. The proxy sends it exactly once, also
  when the transport ends without a finish reason, and sends a single
  `[DONE]` after it. `[DONE]` markers from the transport are not forwarded
  early.
- The `x-openmed-receipt-id` response header repeats
  `openmed_receipt.labels.receipt_id`, so a client can match a stream to its
  receipt before the stream ends.

```json
{
  "receipt_type": "privacy_proxy.chat_completion",
  "decision": "restored",
  "source_schema": "openmed.privacy_proxy.chat_completion.v1",
  "policy": {"policy_id": "strict", "version": null, "digest": "sha256:..."},
  "counts": {
    "entities": 2,
    "entities.NAME": 1,
    "entities.PHONE": 1,
    "placeholders": 2,
    "rejected_placeholders": 0,
    "restored_placeholders": 2,
    "tripwire_residual_entities": 0,
    "unreturned_placeholders": 0
  },
  "digests": {
    "redacted_request": "hmac-sha256:...",
    "redaction_model": "sha256:...",
    "route.decision_event": "sha256:...",
    "route.table": "sha256:...",
    "transport_response": "hmac-sha256:..."
  },
  "labels": {
    "receipt_id": "rcpt_...",
    "route": "chat_completions",
    "route.egress_class": "loopback",
    "route.provider_id": "lab-gpu",
    "route.reason_code": "route_matched",
    "route.route_id": "large-chat"
  },
  "flags": {
    "reply_restored": true,
    "route.shadow": false,
    "stream": false,
    "tripwire_clear": true
  },
  "issued_at": "2026-12-23T00:00:00Z",
  "signature": {"algorithm": "HMAC-SHA256", "key_id": "...", "value": "..."},
  "schema_version": 1
}
```

The receipt records the redaction policy (its name, or `custom` for a name
that is not a lowercase token, and a digest of its settings), a digest of the
redaction model name, the entities redacted by category, the placeholders sent
to the transport, and how many distinct placeholders the reply returned and
the proxy restored. `unreturned_placeholders` counts placeholders the reply
never used. A reply with an unknown, malformed or duplicated placeholder is
rejected with an error instead, so a receipted response always has
`rejected_placeholders: 0` and `reply_restored: true`. A tripwire hit also
stops the request before the transport is called, so `tripwire_clear` is
always `true`. Receipts never hold the prompt, the completion, placeholder
tokens or the values they replace.

The `route.*` keys are the route section: the model-router decision that
chose the upstream. Like every other receipt member they are covered by the
signature.

| Key | Meaning |
| --- | --- |
| `labels["route.provider_id"]` | Provider that served the request. |
| `labels["route.egress_class"]` | Its egress class. |
| `labels["route.reason_code"]` | `route_matched`, or `fallback_selected` when a fallback served it. |
| `labels["route.route_id"]` | Route that matched. |
| `labels["route.fallback_reason"]`, `labels["route.fallback_from"]` | Present only for a fallback: why, and which provider was passed over. |
| `digests["route.table"]` | Digest of the route table that decided. |
| `digests["route.decision_event"]` | Entry hash of the `model_route.decision` event, when an audit sink is configured. |
| `flags["route.shadow"]` | Whether a shadow challenger also saw the request. |

`openmed.service.model_router.receipt_route_section(receipt)` reads the
section back as a dict. `labels.route` without a dot is the proxy endpoint
(`chat_completions`), not the model route.

Receipts are signed with the REST service's receipt signing key settings
(`OPENMED_SERVICE_RECEIPT_SIGNING_SECRET`, its `_FILE` form, or
`OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE`), or with a keyring passed as
`create_app(receipt_signing_keyring=...)`. A signed receipt also binds keyed
digests of the redacted request sent to the transport and, on JSON responses,
of the transport response, and verifies offline:

```python
from openmed.core.schemas import verify_policy_receipt

receipt = response.json()["openmed_receipt"]
assert verify_policy_receipt(receipt, receipt_key).valid
```

Without a key, receipts are unsigned and carry no content digests. The proxy
resolves the key before it calls the transport, so a configured keyring whose
key cannot be read fails the request with `503 privacy_proxy_not_configured`
and the reason `receipt_key_unavailable` without sending anything. A stream
that fails part-way ends with an error event, no receipt and no `[DONE]`.

When you assemble streamed text, skip chunks whose `choices` list is empty,
as you would for the final usage chunk of OpenAI-compatible servers.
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

## Decisions

`POST /v1/decisions` and `POST /decisions` accept the OpenAI-compatible
Decisions body: `model`, a text `input` and `questions` of type `predicate`,
`choice` or `score`, the shape described in
[System One and OpenAI-compatible Decisions bodies](../api/fixed-option-decisions.md#system-one-and-openai-compatible-decisions-bodies).
The proxy
screens the request locally and sends only the screened body to a remote
decision provider.

The route stays off until a [route table](#model-routing) allows it. Each
request resolves with task `classify`, and only a provider declared with the
`openai_decisions` API shape may serve it. Without a route table, or when
the route resolves to a chat provider, the request is refused with
`503 privacy_proxy_not_configured` and reason `api_shape_unsupported` before
anything is sent. Bind the provider to a `DecisionsUpstream`, which posts
the screened body to `<base_url>/decisions` under the
[remote upstream](#remote-upstreams) egress and credential checks:

```python
from openmed.service.model_router import RouteTable
from openmed.service.privacy_proxy import create_app
from openmed.service.privacy_proxy.upstreams import DecisionsUpstream

table = RouteTable.from_mapping(
    {
        "providers": [
            {
                "provider_id": "hosted-decider",
                "api_shape": "openai_decisions",
                "egress_class": "public_internet",
                "endpoint": "https://decisions.example.org/v1/decisions",
            }
        ],
        "routes": [
            {
                "route_id": "hosted-decisions",
                "surface": "proxy",
                "tasks": ["classify"],
                "models": ["triage-decider"],
                "providers": ["hosted-decider"],
                "data_class": "redacted_text",
            }
        ],
    }
)
upstream = DecisionsUpstream(
    "https://decisions.example.org/v1",
    credential_file="/run/secrets/decisions_api_key",
)
app = create_app(route_table=table, upstreams={"hosted-decider": upstream})
```

Every model-visible text is screened with the same rules as the REST
[System One route](../api/fixed-option-decisions.md#de-identifying-system-one-requests),
shared in `openmed.service.decision_screening`:

- the input, each question's instructions, each choice description and each
  score level label is redacted with the proxy policy and checked by the
  outbound tripwire;
- questions are renamed `q0`, `q1`, ... so caller question names never leave;
- the choices of a `choice` question are renamed `option_0`, `option_1`, ...
  and each screened choice value travels in its description, as
  `"<value>"` or `"<value>: <description>"`.

If any text fails redaction or the tripwire, the whole request is refused and
nothing is sent. The number of questions counts against
`OPENMED_PRIVACY_PROXY_MAX_MESSAGES`, and the request text against
`OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS`.

The provider's answer is validated against the screened request:

- an answer that holds an OpenMed placeholder, or a fragment of one, is
  refused with `502 privacy_proxy_response_rejected` and reason
  `unexpected_placeholder`;
- an answer that names an unknown question, choice or level, misses a
  question, or returns a probability outside [0, 1], is refused with the
  same code and reason `decisions_response_invalid`.

Each `choice` is recomputed as the option with the highest returned
probability, whatever the provider's own `choice` field says; a tie keeps
the declared option order. A `score` with level probabilities becomes their
expected level index. Answers then come back under the caller's question
names, choice values and level labels:

```json
{
  "model": "triage-decider",
  "answers": [
    {"type": "predicate", "name": "needs_callback", "probability": 0.73},
    {
      "type": "choice",
      "name": "route_to",
      "choice": "cardiology",
      "probabilities": [
        {"value": "cardiology", "probability": 0.8},
        {"value": "no_action", "probability": 0.2}
      ]
    },
    {
      "type": "score",
      "name": "urgency",
      "score": 0.75,
      "probabilities": [
        {"label": "low", "value": 0, "probability": 0.25},
        {"label": "high", "value": 1, "probability": 0.75}
      ]
    }
  ],
  "openmed": {
    "advisory": "...",
    "autonomous_action": false,
    "remote_unqualified": true,
    "review_required": true
  },
  "openmed_receipt": {"receipt_type": "privacy_proxy.decisions", "...": "..."}
}
```

A remote answer is a review signal only. The proxy never turns it into an
OpenMed `DecisionResult` or guarded suggestion, does not calibrate it as a
local decision and triggers no action. The `openmed` member carries the
decision advisory, and the [receipt](#responses-and-embeddings-receipts)
sets the flags `remote_unqualified: true`, `review_required: true` and
`autonomous_action: false`, with `questions` and `entities` counts.

These requests are refused with HTTP 400 `privacy_proxy_invalid_request`
before the extractor or the transport runs:

| Reason | Request |
| --- | --- |
| `decisions_request_invalid` | A body that is not a valid Decisions request: a missing or empty `model`, `input` or `questions`, an unknown field, a duplicate name or choice, or a bound broken after screening |
| `decisions_request_unsupported` | A message-array or multimodal `input`, or a question type other than `predicate`, `choice` or `score` |

## Responses and embeddings receipts

The Responses, embeddings and [Decisions](#decisions) routes return a
value-free
[`PolicyReceipt`](../api/policy-receipts.md) as the top-level
`openmed_receipt` member, and its digest in the `x-openmed-receipt-id`
header. The receipt records:

- `receipt_type` `privacy_proxy.<api>` and the `api` label;
- the redaction policy (`policy_id` `privacy_proxy.<policy name>` and a
  digest of its settings) and a digest of the redaction model name;
- counts: `text_units` sent through the redactor, `placeholders_sent` to the
  transport, `placeholders_restored` in the response (Responses only),
  `inputs` and `vectors` for embeddings, and `questions` and `entities` for
  Decisions;
- for Decisions, the flags `remote_unqualified`, `review_required` and
  `autonomous_action`;
- a digest of the request id, the transport type, and for an upstream its
  `endpoint_hash`.

It never holds text, placeholders, the replacement map, URLs or credentials.
The receipt is signed with the same receipt signing key settings as
[chat-completion receipts](#policy-receipts), resolved before the transport is
called, and is unsigned without a key. When the request was routed it carries
the same `route.*` section.

Both receipt builders live in one module, `openmed.service.privacy_proxy.receipts`:
`proxy_policy_receipt()` builds the chat-completion receipt, whose header
repeats `labels.receipt_id`, and `privacy_proxy_receipt()` builds the receipt
of the API-shaped routes (Responses, embeddings and Decisions), whose header
carries the receipt digest. Each signs when given an active `SigningKey`.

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
override `stream_item()` for its stream events. `DecisionsUpstream` serves
the [Decisions](#decisions) route only: it posts to `<base_url>/decisions`,
refuses streaming, and refuses every other API with
`upstream_api_unsupported`.

## Model discovery

The proxy also exposes `GET /v1/models` so OpenAI-compatible clients can
discover what it serves before sending a request. The endpoint returns the
single local model id by default and never calls the transport. Declare a
different list with `OPENMED_PRIVACY_PROXY_MODELS` (comma separated) or the
`models=` argument to `create_app`. When the request carries a non-empty
`anthropic-version` header the same ids are returned in the Messages model
list shape. An empty declaration returns an empty list rather than an error.

## Writing a transport

`create_app(transport=...)` accepts either a callable or an object exposing
methods:

- **Method dispatch:** For streaming requests (`"stream": true`), the proxy
  prefers a callable `transport.stream(...)` method when present. Otherwise, if
  `transport` itself is not callable, it calls `transport.complete(...)`.
- **Call signature:** The proxy always passes the redacted `payload` mapping as
  the first positional argument. Using `inspect.signature`, it passes optional
  keyword arguments `request_id`, `stream`, and `metadata` only when the
  target accepts them (or accepts `**kwargs`).
- **`metadata` keys:** `metadata` is a dictionary containing `request_id`,
  `model`, `stream`, and `placeholder_count`.

### Accepted return shapes

- **Non-streaming (`"stream": false`):** `str`, `bytes` (UTF-8),
  `PrivacyGatewayTransportResponse`, an awaitable resolving to one of those, or
  a mapping containing one of `"content"`, `"text"`, `"response"`,
  `"completion"`, `"output"`, or OpenAI-style `choices[0].message.content` /
  `choices[0].text`.
- **Streaming (`"stream": true`):** Any synchronous or asynchronous iterable
  (or awaitable yielding one) of text chunks, `bytes`, chunk mappings, or
  server-sent event (`data: ...`) lines.

### Transport rules

A transport must **never**:

- attempt to restore `OPENMED_PHI` placeholders itself (restoration happens only
  inside the proxy);
- log or persist the payload or response text;
- expect the placeholder replacement map in `metadata` or `payload`.

### Transport examples

Callable transport accepting `metadata`:

```python
from typing import Any


def metadata_transport(
    payload: dict[str, Any],
    *,
    request_id: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "content": (
            f"{request_id}:{metadata['model']}:"
            f"{metadata['placeholder_count']}:{payload['messages'][-1]['content']}"
        )
    }
```

Object transport with separate `complete` and `stream` methods:

```python
from collections.abc import Iterator
from typing import Any


class ObjectTransport:
    def complete(self, payload: dict[str, Any]) -> str:
        return payload["messages"][-1]["content"]

    def stream(self, payload: dict[str, Any]) -> Iterator[str]:
        yield payload["messages"][-1]["content"]
```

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
`ServiceAuthConfig`) and `metrics_enabled` (see [Metrics](#metrics)). An
argument overrides its setting. An invalid setting
stops app creation with an error that names the setting but never echoes its
value.

Authentication reuses the REST service settings and is off unless
`OPENMED_SERVICE_AUTH_ENABLED=true`. API keys
(`OPENMED_SERVICE_AUTH_API_KEYS`) and JWT bearer tokens
(`OPENMED_SERVICE_AUTH_JWKS` or `OPENMED_SERVICE_AUTH_JWKS_FILE`) work as
described in [REST authentication](../serving/authentication.md). The
chat-completions, Responses, embeddings and Messages routes require
the `pii:write` scope, the same scope as `POST /privacy-gateway/complete`.
Both `POST /v1/decisions` and `POST /decisions` require `decisions:write`.
All these routes require credentials even when
`OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT=false`.
To use other scopes, pass an `auth_config` whose `route_scopes` already lists
those routes.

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

## Configuration file

An operator can describe the proxy in one TOML file, review and diff it, and
validate it before anything starts. The format is
`privacy_proxy_config.schema.json` (`$id`
`https://openmed.life/schemas/privacy_proxy_config.schema.json`), registered
in the schema contract registry as `privacy_proxy_config`. Every key is
optional. This file spells out the defaults for a loopback-only proxy:

```toml
# proxy.toml
schema_version = 1

[listen]
host = "127.0.0.1"
port = 8787

[api]
shapes = ["openai_chat_completions"]

[redaction]
model = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
confidence_floor = 0.0

[policy]
name = "strict"
min_confidence = 0.85
disallowed_entity_categories = []

[limits]
max_request_bytes = 16777216
max_messages = 256
max_text_chars = 1000000
max_stream_seconds = 300

[conversation_vault]
enabled = false
```

| Table | Keys | Notes |
| --- | --- | --- |
| `listen` | `host` (`127.0.0.1`), `port` (`8787`), `trusted_hosts` | Omitting `host` binds loopback. `trusted_hosts` replaces `OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS`; `*` is refused. |
| `api` | `shapes` (`["openai_chat_completions"]`) | `anthropic_messages` names the Messages API routes where the build serves them. Routes of shapes left out are removed; a listed shape this build does not serve is refused. |
| `redaction` | `model`, `confidence_floor` (`0.0`) | The confidence floor is passed to the detector. |
| `policy` | `name` (`strict`), `min_confidence` (`0.85`), `disallowed_entity_categories` (`[]`) | A span under `min_confidence` or in a disallowed category blocks the request before any transport call. |
| `limits` | `max_request_bytes`, `max_messages`, `max_text_chars`, `max_stream_seconds` | Same bounds and defaults as the `OPENMED_PRIVACY_PROXY_*` settings above. |
| `auth` | `enabled` (`false`), `deny_by_default` (`true`), `api_keys_file`, `jwks_file`, `jwt_issuer`, `jwt_audiences` | Present, it replaces the `OPENMED_SERVICE_AUTH_*` settings for the proxy. Enabled auth needs at least one credential file. |
| `conversation_vault` | `enabled` (`false`), `ttl_seconds` (`3600`), `max_conversations` (`1024`), `max_entries` (`4096`), `store` (`memory`), `path`, `key_file` | Opt-in placeholder stability across conversation turns; see [Conversation vault](#conversation-vault). `store = "file"` requires `path` and `key_file`. |
| `routes` | `table` | Route-table file for the model router. |

A value in the file overrides the matching environment setting, which
overrides the default. Each value goes through the same validator as its
environment setting, so the bounds above apply unchanged.

Secrets are accepted only as file references. Credential files such as
`api_keys_file` hold the same JSON as `OPENMED_SERVICE_AUTH_API_KEYS` and are
read with the shared secret-file rules: bounded size, UTF-8, and no access
for other users under the production profile. Relative paths resolve against
the directory of the configuration file.

```toml
[auth]
enabled = true
api_keys_file = "secrets/proxy-api-keys.json"
```

A key that names a credential (`api_key`, `token`, `password`, `secret` and
similar) with an inline value is refused with `inline_secret` at its JSON
pointer, for example `/auth/api_key`.

Load the file in Python and pass it to `create_app`:

```python
from openmed.service.privacy_proxy import create_app
from openmed.service.privacy_proxy.settings import load_privacy_proxy_config

config = load_privacy_proxy_config("proxy.toml")
app = create_app(transport=local_transport, **config.create_app_kwargs())
```

`load_privacy_proxy_config` reads at most 1 MiB, parses and validates the
file and builds the settings. Credential files are opened only by
`create_app_kwargs()` (or `resolve_auth_config()`). `config.to_dict()` returns
the value-free effective configuration: file references appear as path
digests, credentials are never read, and `sources` shows whether each
environment-backed value came from the file, the environment or the default.

Invalid files raise `PrivacyProxyConfigError`. Its `findings` list a JSON
pointer and a fixed code for every problem; messages never echo a value, a
path or file content.

| Code | Meaning |
| --- | --- |
| `config_file_unreadable`, `config_file_too_large`, `config_not_utf8`, `invalid_toml` | The file cannot be read or parsed. `invalid_toml` carries the line number. |
| `unknown_key` | A key the schema does not define, at its own pointer. |
| `inline_secret` | A credential given as a value instead of a file reference. |
| `missing_required` | A key required by another key, such as `key_file` for `store = "file"`. |
| `invalid_type`, `invalid_format`, `invalid_items`, `out_of_range`, `not_allowed`, `non_finite_number`, `invalid_value` | A value of the wrong type, shape or range. |
| `unsupported_schema_version` | `schema_version` is not `1`. |
| `auth_credentials_required`, `auth_credentials_empty` | Enabled auth names no credential file, or the files hold no credential. |
| `credential_file_invalid`, `secret_file_*` | A credential file is not valid JSON or breaks the secret-file rules. |
| `environment_setting_invalid` | An `OPENMED_*` setting used as the fallback for an omitted key is invalid. |
| `non_loopback_bind_requires_auth` | `listen.host` is not loopback-only and authentication is off (reported by `openmed proxy`). |
| `api_shape_unavailable` | A shape in `api.shapes` is not served by this build (reported by `openmed proxy`). |
| `app_configuration_invalid` | The app refused the resolved settings (reported by `openmed proxy`). |

## Command line

`openmed proxy` runs the proxy from a configuration file. Both commands need
the `service` extra (`pip install "openmed[service]"`); without it they exit 2
with `service_extra_missing`.

```bash
openmed proxy check --config proxy.toml --json
openmed proxy serve --config proxy.toml
```

`openmed proxy check` validates the file, reads the credential files and
builds the app without opening a socket. It prints the value-free effective
configuration: the listener and whether it is loopback-only, the enabled API
shapes and served routes, credential counts, path digests, and whether an
upstream transport is configured. It exits 0 when the proxy can start and 1
with the findings when it cannot. With `--json` the findings sit in
`data.findings` and the envelope carries `"outcome": "check_failed"`.

`openmed proxy serve` runs the same checks, then serves the app with Uvicorn
on `listen.host` and `listen.port` (`127.0.0.1:8787` by default). A refused
file exits 2 before anything binds. The listener has these safeguards:

- A host that is not loopback-only (`0.0.0.0`, `::`, a routable address or
  any name other than `localhost`) is refused with
  `non_loopback_bind_requires_auth` unless authentication is enabled, in the
  `[auth]` table or through `OPENMED_SERVICE_AUTH_ENABLED` when the file has
  no `[auth]` table.
- Access logs use the structured, value-free formatter of the REST launcher,
  and the `server` header is off.
- Connection bounds come from `OPENMED_SERVICE_LIMIT_CONCURRENCY`,
  `OPENMED_SERVICE_TIMEOUT_KEEP_ALIVE` and
  `OPENMED_SERVICE_TIMEOUT_GRACEFUL_SHUTDOWN`, as for the REST service.

The configuration file does not configure an upstream transport yet, so
completion requests from `openmed proxy serve` fail closed with
`503 privacy_proxy_not_configured` and no network call. `GET /health` reports
`"transport_configured": false`. Use `create_app(transport=...)` with
`config.create_app_kwargs()` to serve with a local transport today.

Keys that validate but that this build does not act on produce warnings,
not failures. `check` lists them under `warnings`, and `serve` writes them to
standard error as `privacy proxy warning <pointer>: <code>`:

| Warning | Meaning |
| --- | --- |
| `route_table_not_enforced` | `routes.table` is set, but this build does not route through the model router yet. |

`check` also reports `conversation_vault` with `enabled`, the `store` and the
number of live conversations and sealed entries.

## Conversation vault

Placeholders are request-scoped by default: the same name gets a new
placeholder in every turn, so the upstream model cannot tell it is one person,
and a placeholder it repeats from an earlier turn is rejected as unknown. The
opt-in conversation vault keeps one placeholder per identifier for the life of
a conversation:

```toml
[conversation_vault]
enabled = true
ttl_seconds = 3600
```

A client opts a request in with the `x-openmed-conversation-id` header. The
id is 1 to 128 characters from `A-Z a-z 0-9 . _ : -` and starts with a letter
or digit; anything else is refused with `400 conversation_id_invalid`. Use an
opaque id such as a random UUID, never a patient or account identifier.
Requests without the header keep request-scoped placeholders. With the vault
disabled, the header is refused with `400 conversation_vault_disabled`.

Within a conversation:

- The same identifier, matched by its detected category and exact text, gets
  the same placeholder in every turn.
- The response restoration map holds every placeholder issued in the
  conversation, so a placeholder the model repeats from an earlier turn is
  restored. Placeholders never issued in that conversation, including
  another conversation's, are still rejected with `unknown_placeholder`.
- The conversation expires `ttl_seconds` after its last turn. After that, its
  placeholders are rejected, and a new turn with the same id starts a fresh
  conversation that never reuses an old placeholder.
- `DELETE /v1/openmed/conversations/{conversation_id}` clears it at once and
  answers `204`, whether or not the conversation existed. With
  authentication enabled it needs the `pii:write` scope, like the completion
  routes.
- At `max_entries` identifiers, a turn with a new identifier is refused with
  `413 conversation_vault_full` before any transport call; known identifiers
  keep working. At `max_conversations`, the least recently used conversation
  is dropped.

The vault never stores the conversation id or an identifier in the clear. It
keys conversations by an HMAC of the id and identifiers by an HMAC of their
category and text. Original values are sealed with the scheme of
`EncryptedMappingVault`, an HMAC-SHA256 keystream with an HMAC-SHA256 tag
over the ciphertext and its conversation and placeholder. They stay sealed in
memory and are opened only to build one request's restoration map. The memory
store uses a random per-process key, so a restart forgets every conversation.

The file store keeps conversations across restarts:

```toml
[conversation_vault]
enabled = true
store = "file"
path = "state/conversation-vault.json"
key_file = "secrets/conversation-vault.key"
```

The key file must hold at least 32 bytes, for example the output of
`python -c "import secrets; print(secrets.token_urlsafe(48))"`. It is read
with the same secret-file rules as the credential files, so the production
profile refuses a key file that other users can read. The vault file holds
only HMAC keys, placeholders, expiry times and sealed values. It is rewritten
atomically with owner-only permissions when a turn changes it, and expired
conversations are dropped from it. `openmed proxy check` opens the file and
checks every sealed entry against the key. A wrong key or a modified file is
refused with `conversation_vault_integrity` at `/conversation_vault/path`, and
a short key with `conversation_vault_key_too_short` at
`/conversation_vault/key_file`. A turn whose vault write fails is refused with
`502 conversation_vault_write_failed` before any transport call.

## Container image

`Dockerfile.proxy` builds an image that runs `openmed proxy serve`. It sits on
a digest-pinned `python:3.11-slim` base and installs
`openmed[onnx-runtime,service]`, so redaction runs on ONNX Runtime on the CPU
and no Torch is installed. The image runs as the non-root UID/GID `65532`,
listens on port `8787` and defines a `HEALTHCHECK` against `GET /health`. It
contains no model weights and no configuration. The registry image is
published by maintainers; until then, build it from a checkout:

```bash
docker build -f Dockerfile.proxy -t openmed-proxy:local .
```

The proxy inside the container must listen on `0.0.0.0` to be reachable
through the published port. That makes it a non-loopback listener, so the
configuration must enable authentication or `openmed proxy serve` exits 2
before binding. Keep `listen.port = 8787`, because the health check probes
that port, and change the host side of `-p` instead. Because the image has no
Torch, `redaction.model` must name a model with an ONNX export:

```toml
[listen]
host = "0.0.0.0"
port = 8787

[redaction]
model = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android"

[auth]
enabled = true
api_keys_file = "secrets/proxy-api-keys.json"
```

The image sets `OPENMED_PROFILE=prod`, which refuses credential files that
other users can read. Write `secrets/proxy-api-keys.json` with the hashed key
and the `pii:write` scope the completion routes need:

```json
[{"id": "proxy", "key_hash": "sha256:<sha256-hex-digest>", "scopes": ["pii:write"]}]
```

Then let the container user read it and no one else:

```bash
sudo chown 65532:65532 secrets/proxy-api-keys.json
sudo chmod 0400 secrets/proxy-api-keys.json
```

Run the proxy with one command. The host port binds to `127.0.0.1`, so only
this machine can reach it. The root filesystem is read-only, `/tmp` is a
tmpfs, and downloaded models persist in a named cache volume:

```bash
docker run --rm --read-only --tmpfs /tmp \
  -p 127.0.0.1:8787:8787 \
  -v ./proxy.toml:/etc/openmed/proxy.toml:ro \
  -v ./secrets:/etc/openmed/secrets:ro \
  -v openmed-proxy-cache:/home/nonroot/.cache \
  openmed-proxy:local
```

`api_keys_file` is relative to the configuration file, so
`secrets/proxy-api-keys.json` resolves to
`/etc/openmed/secrets/proxy-api-keys.json` inside the container. Check a
configuration with the same mounts before serving it:

```bash
docker run --rm --read-only --tmpfs /tmp \
  -v ./proxy.toml:/etc/openmed/proxy.toml:ro \
  -v ./secrets:/etc/openmed/secrets:ro \
  --entrypoint openmed openmed-proxy:local \
  proxy check --config /etc/openmed/proxy.toml --json
```

Clients send the API key in the `x-api-key` header to
`http://127.0.0.1:8787/v1/chat/completions`. The first completion request
downloads the redaction model into the cache volume. Set `OPENMED_OFFLINE=1`
with `-e` once the cache is warm to keep the container offline. Exposing the
port beyond loopback (for example `-p 8787:8787`) is a deployment decision.
Put the proxy behind TLS and your own network policy first, and list the
public host names in `listen.trusted_hosts`.

The `Container Multi-Arch` workflow builds the image for `linux/amd64` on
pull requests, and also for `linux/arm64` on pushes, without pushing it. The
smoke job checks the user and the absence of Torch. It confirms that an
exposed listener without auth exits 2, that `/health` answers, that a
request without a key gets `401`, and that an authenticated request fails
closed with `503`.


## Metrics

The proxy can export Prometheus counters at `GET /metrics`. The route is
absent unless `OPENMED_PRIVACY_PROXY_METRICS_ENABLED=true` or
`create_app(metrics_enabled=True)`. Like the REST service's `/metrics`, it
needs no credentials when authentication is on, and the trusted-host check
still applies.

| Metric | Labels | Counts |
| --- | --- | --- |
| `openmed_proxy_requests_total` | `api_shape`, `outcome`, `reason` | Finished completion requests |
| `openmed_proxy_placeholders_total` | `direction` | Placeholders inserted into outbound requests (`outbound`) or restored in responses (`inbound`) |

Every label value comes from a closed list:

- `api_shape`: `chat_completions` or `chat_completions_stream`.
- `outcome`: `redacted` for a request that completed, `refused` for a 4xx
  error, `failed` for a 5xx error or stream error event.
- `reason`: `none` for a completed request, otherwise the error envelope's
  reason code from the table below. A streaming client that disconnects
  early is counted as `failed` with `client_disconnected`. A code outside the
  list is exported as `other`.

Labels never carry request ids, model names, hashes, placeholders or message
text. Requests rejected by the trusted-host, authentication or byte-limit
checks never reach the proxy routes, so they are not counted here.

```bash
OPENMED_PRIVACY_PROXY_METRICS_ENABLED=true uvicorn my_proxy:app --host 127.0.0.1 --port 8081
curl -s http://127.0.0.1:8081/metrics
```

## Error codes

Each route answers errors in the shape its client SDK parses, so an SDK
raises its typed error with the refusal reason instead of a parse failure.
The status code is the same on every route, the message is fixed, and no
error carries request text, placeholders or the replacement map.

The chat-completions, Responses, embeddings and Decisions routes use the
OpenAI error shape. It keeps the 4.x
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

| Status | OpenAI `type` (OpenAI-shaped routes) | Messages `type` (`/v1/messages`) |
| --- | --- | --- |
| 400, 408, 415 | `invalid_request_error` | `invalid_request_error` |
| 401 | `authentication_error` | `authentication_error` |
| 403 | `permission_error` | `permission_error` |
| 413 | `invalid_request_error` | `request_too_large` |
| 429 | `rate_limit_error` | `rate_limit_error` |
| 502, 503 | `server_error` | `api_error` |
| 504 | `server_error` | `timeout_error` |

Host, authentication and body-size rejections happen before routing, in the
shared service envelope. On the chat-completions, Responses, embeddings,
Decisions and Messages routes (with and without `/v1`) the proxy re-renders
them in the route's shape, keeping their status and headers such as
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
| 400 | `privacy_proxy_invalid_request` | `reasoning_effort_invalid`, `invalid_json`, `messages_required`, `invalid_message`, `message_role_required`, `message_content_required`, `message_content_invalid`, `unsupported_content_part`, `model_invalid`, `stream_invalid`, `request_id_invalid`, `tool_arguments_invalid`; also the reasons in [Responses API](#responses-api), [Embeddings](#embeddings), [Decisions](#decisions) and [Messages-shaped requests](#messages-shaped-requests) |
| 413 | `privacy_proxy_limit_exceeded` | `message_count_exceeded`, `text_length_exceeded` |
| 400 | `privacy_proxy_redaction_failed` | `redaction_failed`, `outbound_tripwire_detected`, `thinking_block_contains_identifier`, `placeholder_collision` and policy reasons |
| 502 | `privacy_proxy_transport_failed` | `transport_failed`, `transport_not_callable`, `invalid_transport_response`; for [remote upstreams](#remote-upstreams) `upstream_redirect_refused`, `upstream_unauthorized`, `upstream_rate_limited`, `upstream_client_error`, `upstream_server_error`, `upstream_unexpected_status`, `upstream_unreachable`, `upstream_invalid_response`, `upstream_response_too_large`, `upstream_request_invalid`, `upstream_api_unsupported`, and the reasons listed under [Messages API upstream](#messages-api-upstream) |
| 502 | `privacy_proxy_response_rejected` | `response_rejected`, `duplicate_placeholder`, `mangled_placeholder`, `invalid_stream_chunk`, `tool_arguments_invalid` and restoration reasons; for [Decisions](#decisions) `unexpected_placeholder`, `decisions_response_invalid` |
| 502 | `privacy_proxy_error` | `privacy_proxy_error` (unexpected failure) |
| 503 | `privacy_proxy_not_configured` | `missing_transport`, `receipt_key_unavailable`, `upstream_credential_unavailable` and the model-router reasons listed under [Model routing](#model-routing); `egress_denied` for [remote upstreams](#remote-upstreams) |
| 503 | `privacy_proxy_upstream_denied` | `egress_denied` from the [Messages API upstream](#messages-api-upstream) |
| 504 | `privacy_proxy_timeout` | `upstream_timeout` from [remote upstreams](#remote-upstreams) |
| 504 | `privacy_proxy_upstream_timeout` | `upstream_timeout` from the [Messages API upstream](#messages-api-upstream) |
| Stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |

Every error raised by the completion routes carries `x-privacy-proxy: local`,
so a client can tell a proxy refusal from an error produced elsewhere on the
path. These errors also carry `x-request-id`, with the same value a successful
response to that request would have, when the request has a valid
`X-Request-ID` header, or has no such header and its body parsed to a JSON
object. The value is a digest, not the header text itself. There is no
`x-request-id` when the header is invalid, or when it is absent and the body
did not parse to a JSON object. Rows marked as a shared envelope come from
middleware and do not carry these headers. A stream event cannot add headers,
but its `200` response already has both.

These checks cover inbound requests only. With a route table, the model router
decides which provider receives the redacted payload; without one, the
transport you inject decides. Use an upstream from
[Remote upstreams](#remote-upstreams) to put remote calls under the egress
policy.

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
chat route. Extra text-block fields such as `citations` are redacted
along with other metadata. Top-level `tools` and `tool_choice` are tool contract, not
content: they are forwarded byte-identical, and a request whose tool fields hold
an identifier fails closed (`tool_definition_contains_identifier`), the same
boundary as the chat route (#5518). Other string fields, such as `metadata`, are
redacted the same way as on the chat route. Transport metadata carries
`"api": "messages"`.

Messages requests go through the [model router](#model-routing) like the
other routes: with a route table, only a provider declared with the
`messages` API shape (or an in-process `local_only` transport) may serve
them, and any other provider is refused with `api_shape_unsupported` before
anything is sent.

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
such as `image`, `document`, `unknown` or `invalid`. It never echoes part data.
The `system` field accepts text only. A `tool_use` without a non-empty `id` and `name` or an
object `input` returns `tool_use_invalid`; a `tool_result` without a
non-empty `tool_use_id`, with a non-boolean `is_error`, or with `content`
that is neither a string nor a list returns `tool_result_invalid`. The
text-length limit counts every string the proxy sends to the detector,
including tool-input text under `type` keys.

Invalid requests return HTTP 400 with a stable `reason` such as
`max_tokens_invalid`, `messages_required` or `message_role_invalid`, and no
request text. Until their redaction rules exist, the route fails closed on
other content blocks (`content_block_unsupported`). Signed `thinking` and `redacted_thinking` blocks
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
address, a date and a secret) in every request location of the three upstream
API shapes:

- chat completions and Messages: system prompts, user text, multi-part text,
  tool-call arguments and `tool_use` inputs, tool results, earlier turns,
  request metadata, inbound headers and streaming requests;
- [Decisions](#decisions): the context document in `input`, every question's
  instructions, every choice value and description, every score level label,
  the question names and inbound headers.

It captures everything the upstream receives, through an injected transport
and through `httpx.MockTransport` behind the Messages API and Decisions
upstreams (URL, headers and body), and fails if any sentinel appears,
compared case-folded and with whitespace collapsed or removed. JSON held in
strings, such as tool-call arguments, is decoded and searched too. Failures
name the location path and sentinel id, never the value. The suite runs
offline and refuses real socket connections.

Two negative controls show the suite can fail. With a detector that finds
nothing, every planted location of each shape must be reported, except
Decisions question names, which are replaced by `q0`, `q1`, ... rather than
redacted. A test double that skips redaction of Decisions option labels
(choice values and descriptions, and level labels) must be reported at
exactly those labels.

| Release gate | Upstream shapes | Proof |
| --- | --- | --- |
| No-egress proof | OpenAI chat completions (`/v1/chat/completions`), Messages (`/v1/messages`), Decisions (`/v1/decisions`) | `test_egress_sentinels.py`: one sentinel case per shape through an injected transport, the Messages and Decisions upstreams through `httpx.MockTransport`, and the negative controls above |

Tool-call and tool-use identifiers (`id`, `tool_call_id`, `tool_use_id`) and
function and tool names are forwarded byte for byte so that calls and results
stay linked. Do not put identifiers in them.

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
| `message_content_invalid` | 400 | `privacy_proxy_invalid_request` | Message content is neither text nor a supported list of parts. | Send a supported text shape. |
| `unsupported_content_part` | 400 | `privacy_proxy_invalid_request` | The proxy cannot redact a media or unknown content part. | Remove unsupported parts before sending the request. |
| `tool_arguments_invalid` | 400 or 502 | `privacy_proxy_invalid_request` or `privacy_proxy_response_rejected` | A tool call has invalid JSON arguments in a request or response. | Use a string containing valid JSON for the arguments. |
| `conversation_id_invalid` | 400 | `privacy_proxy_invalid_request` | A conversation header was repeated or malformed. | Send a single valid identifier. |
| `conversation_vault_disabled` | 400 | `privacy_proxy_invalid_request` | A conversation header was supplied without a configured vault. | Omit the header or configure the vault. |
| `reasoning_effort_invalid` | 400 | `privacy_proxy_invalid_request` | Reasoning effort is not a short lowercase setting token. | Supply a supported token or omit the field. |
| `tool_definition_contains_identifier` | 400 | `privacy_proxy_invalid_request` | A tool definition or response schema contains an identifier. | Keep identifying data out of configuration fields. |
| `receipt_key_unavailable` | 503 | `privacy_proxy_not_configured` | The configured signing key cannot be resolved. | Restore access to the active key before retrying. |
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
