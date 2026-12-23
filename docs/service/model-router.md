# Model Router

The model router decides which declared provider may serve each model call
made by the [local privacy proxy](privacy-proxy.md), the REST
[`POST /privacy-gateway/complete`](../rest-service.md#post-privacy-gatewaycomplete)
endpoint and the external stage of the MCP clinical pipeline (see
[MCP client connections](../mcp-clients.md#canonical-clinical-agent-workflow)).
It decides before a request body is built or a socket is opened. Anything
that no route allows is denied.

This page is for operators writing a route table. The reference for the
table format, `RouteTable`, `RouteContext` and `RouteDecision` is in
[Service Egress Policy](../serving/egress-policy.md#model-routes-and-route-decisions).

## Deny by default

A route table declares providers and an ordered list of routes. The router
checks routes in table order. The first route that serves the call's surface,
task and model alias, and accepts its data class, wins. That route's first
provider serves the call.

There is no implicit route and no fallback to an environment variable once a
table is configured. An empty table denies every call. A denied call:

- makes no network call and builds no request body;
- reaches the client as a reason code, plus the provider id and egress class
  when a provider was chosen;
- never echoes the model alias, the task, the prompt, an endpoint URL, a
  credential path or the table digest.

A route allows a call. It does not open the network: the
[egress policy](../serving/egress-policy.md) still authorizes every
connection that OpenMed's HTTP transport makes, and refuses it with
`egress_denied` when no egress rule matches.

## Egress classes

Each provider declares the egress class that says where data sent to it can
go. The class is checked against the endpoint when the table loads, without
DNS.

| Class | Endpoint | Use it for |
| --- | --- | --- |
| `local_only` | None | An in-process model. Bind its transport yourself. |
| `loopback` | `localhost` or a loopback IP literal | A model server on the same host, such as a local vLLM or llama.cpp server. |
| `private_network` | A private-range IP literal | A GPU server inside your network. |
| `public_internet` | Any other endpoint, including every hostname except `localhost` | A hosted model API. |

Declare the narrowest class your endpoint proves. A hostname can never prove
less than `public_internet`, so a server inside your network that is reached
by name is `public_internet` until you address it by IP literal. A wider
class than needed loads, a narrower one is refused with
`egress_class_mismatch`. The class is also a promise about the transport you
bind: a transport for a `local_only` provider must not open a socket.

## Data classes and the outbound tripwire

Every route states the most sensitive data class it accepts, from least to
most sensitive: `value_free`, `redacted_text`, `raw_text`. The provider a
route picks must also be allowed to receive that class:

| Data class | `local_only` | `loopback` | `private_network` | `public_internet` |
| --- | --- | --- | --- | --- |
| `value_free` | allowed | allowed | allowed | allowed |
| `redacted_text` | allowed | allowed | tripwire passed | tripwire passed |
| `raw_text` | allowed | `allow_raw_text = true` | never | never |

A route that would send `raw_text` to a remote provider fails to load with
`raw_text_to_remote_provider`, so no table can override the last row. The
[data-class matrix](../serving/egress-policy.md#data-class-matrix) section has
the load-time rules.

Each surface redacts locally before it calls a provider, so each asks for
`redacted_text`, and each calls a provider only after the outbound tripwire
found nothing in the redacted content:

| Surface | Task | Model alias | Data class | Tripwire |
| --- | --- | --- | --- | --- |
| `proxy` | `x-openmed-task` header, `chat` without it | The request's `model` field | `redacted_text` | Run on every redacted text leaf before routing. |
| `gateway` | `x-openmed-task` header, `chat` without it | `privacy-gateway` | `redacted_text` | Run by the privacy gateway before it calls the routed transport. |
| `mcp` | `code_lookup` for the `ground` stage | `privacy-gateway` | `redacted_text` | Run by the privacy gateway before it calls the routed transport. |

Tasks come from a closed vocabulary: `chat`, `summarize`, `extract`,
`classify`, `deidentify` and `code_lookup`. A task outside it, or one that no
route for the surface and alias lists, is denied with `task_not_allowed`.

## How each surface finds its route and transport

A decision names a provider. The surface then needs a transport for that
provider.

| Surface | Route table | Transports | Circuit breakers | Without a table |
| --- | --- | --- | --- | --- |
| `proxy` | `create_app(route_table=...)` | `upstreams={provider_id: transport}`, for `openai_chat` and `openmed_local` providers | `create_app(resilience=...)`, opt-in | `create_app(transport=...)` becomes the `local_only` provider `injected-transport` |
| `gateway` | `app.state.model_route_table` | `app.state.model_route_transports` | The service runtime's | `app.state.privacy_gateway_transport` (`local_only`), then `OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT` (`public_internet`) |
| `mcp` | `create_mcp_server(model_route_table=...)` | `model_route_transports=...` | The service runtime's | An injected privacy-gateway provider (`local_only`), then `OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT` (`public_internet`) |

On the `gateway` and `mcp` surfaces, an `openmed_local` provider with an
endpoint and no `credential_file` needs no bound transport: OpenMed builds its
egress-checked HTTP transport for it. Every other routed provider needs a
transport bound under its provider id, or the call is denied with
`provider_transport_missing`. A transport bound to an undeclared provider id
is refused with `provider_not_declared`: when the proxy app is created, and on
each call on the gateway and MCP surfaces.

Without a table, `OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT` is translated into
a one-provider table: the `public_internet` provider `legacy-privacy-gateway`
with one `redacted_text` route that serves every task and alias on that
surface. An injected transport gets the same kind of route as the
`local_only` provider `injected-transport`.

## Fallback and circuit breakers

A route may list several providers. The first is the primary. When the
surface has circuit breakers, every call to a provider is recorded in that
provider's breaker. When the primary's circuit is open, the next listed
provider that is available, passes the data-class matrix and has an egress
class no broader than the primary's serves the call (`fallback_selected`).
A `local_only` primary therefore never fails over to a network provider. When
no provider qualifies, the call is denied with `no_eligible_fallback`. Calls
are recorded but never retried by the router, so a request is not sent to a
provider twice. See
[Fallback never widens egress](../serving/egress-policy.md#fallback-never-widens-egress).

## Example tables

Save a table as `routes.json` (or the same content as TOML) and check it
offline before you deploy it:

```bash
openmed router check routes.json
openmed router explain --surface proxy --task chat --model hosted-model \
  --data-class redacted_text --tripwire-passed routes.json
```

`check` exits 0 for a valid table and prints the providers with endpoint
digests instead of URLs. `explain` prints the decision for one synthetic
call. Each table below passes `openmed router check`.

### Local only

Every call stays in process. The proxy serves every model alias from one
in-process model, so no data leaves the host.

```json
{
  "providers": [
    {
      "provider_id": "local-chat",
      "api_shape": "openmed_local",
      "egress_class": "local_only"
    }
  ],
  "routes": [
    {
      "route_id": "proxy-local",
      "surface": "proxy",
      "tasks": ["chat", "summarize"],
      "models": ["*"],
      "providers": ["local-chat"],
      "data_class": "redacted_text"
    }
  ]
}
```

Bind the in-process model with `create_app(route_table=table,
upstreams={"local-chat": transport})`.

### Local plus one public provider with redaction

Requests that name `hosted-model` go to a hosted API, and every other alias
stays local. The hosted route accepts `redacted_text` at most, and a
`public_internet` provider receives it only after the tripwire passed, so
the hosted provider only ever receives what the proxy has redacted and
checked.

```json
{
  "providers": [
    {
      "provider_id": "local-chat",
      "api_shape": "openmed_local",
      "egress_class": "local_only"
    },
    {
      "provider_id": "hosted-chat",
      "api_shape": "openai_chat",
      "egress_class": "public_internet",
      "endpoint": "https://llm.example.com/v1/chat/completions",
      "credential_file": "/run/secrets/hosted-chat-key"
    }
  ],
  "routes": [
    {
      "route_id": "proxy-hosted",
      "surface": "proxy",
      "tasks": ["chat"],
      "models": ["hosted-model"],
      "providers": ["hosted-chat"],
      "data_class": "redacted_text"
    },
    {
      "route_id": "proxy-local",
      "surface": "proxy",
      "tasks": ["chat"],
      "models": ["*"],
      "providers": ["local-chat"],
      "data_class": "redacted_text"
    }
  ]
}
```

Order matters: the specific `hosted-model` route comes before the wildcard
route. Bind both transports with `upstreams={"local-chat": ...,
"hosted-chat": ...}`.

### One table for every surface

One table can serve all three surfaces. Here the proxy uses a model server on
the same host, the REST gateway uses a hosted OpenMed-compatible endpoint, and
the MCP `ground` stage uses a lookup server inside the network, with an
in-process fallback when that server's circuit is open. The gateway and MCP
network providers are `openmed_local` with an endpoint and no credential file,
so they need no bound transport. The in-process fallback does.

```json
{
  "providers": [
    {
      "provider_id": "lab-vllm",
      "api_shape": "openai_chat",
      "egress_class": "loopback",
      "endpoint": "http://127.0.0.1:8000/v1/chat/completions"
    },
    {
      "provider_id": "hosted-gateway",
      "api_shape": "openmed_local",
      "egress_class": "public_internet",
      "endpoint": "https://gateway.example.com/v1/complete"
    },
    {
      "provider_id": "lab-grounder",
      "api_shape": "openmed_local",
      "egress_class": "private_network",
      "endpoint": "http://10.0.0.12:8080/v1/complete"
    },
    {
      "provider_id": "local-grounder",
      "api_shape": "openmed_local",
      "egress_class": "local_only"
    }
  ],
  "routes": [
    {
      "route_id": "proxy-chat",
      "surface": "proxy",
      "tasks": ["chat"],
      "models": ["*"],
      "providers": ["lab-vllm"],
      "data_class": "redacted_text"
    },
    {
      "route_id": "gateway-chat",
      "surface": "gateway",
      "tasks": ["chat", "summarize"],
      "models": ["privacy-gateway"],
      "providers": ["hosted-gateway"],
      "data_class": "redacted_text"
    },
    {
      "route_id": "mcp-grounding",
      "surface": "mcp",
      "tasks": ["code_lookup"],
      "models": ["privacy-gateway"],
      "providers": ["lab-grounder", "local-grounder"],
      "data_class": "redacted_text"
    }
  ]
}
```

The egress policy must also allow both network endpoints for the
`privacy_gateway` purpose, with one `OPENMED_EGRESS_RULES` entry each. The
rule for the private address also needs `cidrs` that include it, and names
the `http` scheme.

## Offline mode overrides every allow rule

`OPENMED_OFFLINE` (or `local_only` on the OpenMed config the service runs
with) overrides every route. A route table can never reopen egress that
offline mode closed:

- the router denies a route whose primary provider is `private_network` or
  `public_internet` with `offline_mode`, before it looks at the data class or
  any fallback, and only `local_only` or `loopback` providers can serve as a
  fallback. A remote primary is not silently swapped for a local provider: to
  serve a task offline, give it a local route or a local primary;
- the HTTP transport that the gateway and MCP surfaces build for a provider is
  authorized again by the egress policy on every attempt, and the policy
  refuses every outbound connection in offline mode;
- `local_only` and `loopback` providers keep working.

The mode is read on every call, so switching it on takes effect without a
restart.

## Reason codes

Route decisions report these codes:

| Reason code | Meaning |
| --- | --- |
| `route_matched` | Allowed: a route serves the call and its first provider answers it. |
| `fallback_selected` | Allowed: the primary's circuit is open and a provider no broader than it answers. |
| `no_route` | Denied: the table is empty, or no route serves the surface, task and model alias. The MCP surface also uses it when nothing is configured. |
| `task_not_allowed` | Denied: the task is outside the vocabulary, or no route for the surface and alias lists it. |
| `data_class_not_allowed` | Denied: a route serves the call, but none accepts its data class. |
| `raw_text_not_permitted` | Denied: the matrix forbids raw text for the route's provider. |
| `tripwire_not_passed` | Denied: redacted text for a remote provider without a passing tripwire. |
| `offline_mode` | Denied: offline mode is on and the route's provider is not `local_only` or `loopback`. |
| `no_eligible_fallback` | Denied: the primary's circuit is open and no listed provider qualifies. |
| `invalid_context` | Denied: the surface, data class or model alias is malformed. |

Binding a decision to a transport adds:

| Reason code | Meaning |
| --- | --- |
| `provider_transport_missing` | The routed provider has no bound transport, and OpenMed cannot build one. |
| `api_shape_unsupported` | The routed provider's API shape is not one the surface can call. The proxy calls `openai_chat` and `openmed_local`. |
| `provider_not_declared` | A bound transport names a provider the table does not declare. |

Where each surface reports a denial:

| Surface | Response |
| --- | --- |
| `proxy` | `503 privacy_proxy_not_configured` with the reason code in `details.reason`. |
| `gateway` | `503 privacy_gateway_not_configured` with the reason code in `details.reason`; `missing_external_endpoint` when nothing is configured. |
| `mcp` | Pipeline `status: "failed"` with error code `model_route_denied`; `details` holds `reason_code`, `provider_id` and `egress_class`. The artifacts of the stages that ran are kept. |

A table that fails to load raises `ModelRouteError` with a value-free reason
code and the JSON pointer of the offending field, never its value.
`openmed router check` prints both.
