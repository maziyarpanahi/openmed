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

## Model routing

Every completion request is resolved to a model-router decision before any
transport is called. The decision uses the `proxy` surface, the task named by
the `x-openmed-task` header (`chat` when the header is absent), the request's
`model` field as the model alias, and the `redacted_text` data class, because
only the redacted payload leaves the proxy. Routing happens after the outbound
tripwire has passed on every redacted text leaf, so the decision may pick a
`private_network` or `public_internet` provider. See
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
| 503 | `privacy_proxy_not_configured` | `missing_transport`, `receipt_key_unavailable` and the model-router reasons listed under [Model routing](#model-routing) |
| Stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |

These checks cover inbound requests only. With a route table, the model router
decides which provider receives the redacted payload. An injected transport
still decides where redacted payloads go.

This is a privacy boundary, not a compliance certification or a clinical
decision system. Use synthetic fixtures in development and validate residual
risk for the deployment context.
