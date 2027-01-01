# Service Egress Policy

Every outbound connection that the OpenMed service opens goes through one
fail-closed policy in `openmed.service.egress`. The policy authorizes the
operation before the adapter serializes a request body or opens a transport.
An operation with no decision does not run.

The policy covers webhook callbacks, KServe remote inference, SMART backend
services and FHIR Bulk Data, the OpenHIM mediator, the privacy gateway and
privacy-proxy upstreams, the OTLP trace exporter, and MCP OAuth metadata
discovery. It runs inside the
process. It does not replace an OS-level or network-level egress control.

## Modes

| Mode | Default for | Behaviour |
| --- | --- | --- |
| `deny` | none (opt-in) | Refuses every outbound operation. |
| `enforce` | `OPENMED_PROFILE=prod`, unset, or any other profile | Allows only operations that match a rule. |
| `permissive` | `OPENMED_PROFILE=dev` and `test` | Also allows HTTPS or gRPCS to public addresses without a rule. |

Set the mode explicitly with `OPENMED_EGRESS_MODE=deny|enforce|permissive`.
`OPENMED_OFFLINE` (or a policy built with `local_only=True`) overrides every
mode and rule. Offline mode is checked again on every attempt, redirect, and
resolution, so switching it on also stops retries that are already running.

## Rules

Rules come from `OPENMED_EGRESS_RULES` (a JSON array) and from the JSON file
named by `OPENMED_EGRESS_RULES_FILE` (an array or `{"rules": [...]}`). When
both are set, the rules from both are combined. An invalid rule stops service
startup with a reason code. The error never repeats the rule's values.

```json
[
  {"purposes": ["webhook"], "destination": "https://hooks.example.org"},
  {
    "purposes": ["smart_token", "fhir_bulk"],
    "destination": "https://fhir.example.org",
    "allow_credentials": true
  },
  {
    "purposes": ["openhim"],
    "destination": "http://openhim-core:8080",
    "cidrs": ["10.20.0.0/16"],
    "allow_credentials": true
  }
]
```

| Field | Meaning |
| --- | --- |
| `purposes` | Required. One or more of `webhook`, `remote_inference`, `smart_token`, `fhir_bulk`, `openhim`, `privacy_gateway`, `trace_export`, `connector_metadata`. |
| `destination` | Required. One exact origin: scheme, host, and optional port. Paths, queries, wildcards, and user info are rejected. Schemes are `http` and `https`, plus `grpc` and `grpcs` for remote inference. |
| `cidrs` | Networks the resolved addresses must fall within. These networks may be private or loopback. Without `cidrs`, a hostname must resolve to public addresses only, and an IP-literal destination allows exactly that address. |
| `allow_credentials` | Allows bearer tokens, basic auth, client assertions, and credential headers to reach this destination. Webhook HMAC signatures are not counted as credentials. |
| `allow_redirects` | Allows a redirect back to this origin. Each hop is authorized again. |
| `max_request_bytes` | Request-body budget for this rule. The default is 16 MiB. |
| `max_timeout_seconds` | Highest per-request deadline allowed for this rule. The default is 300 seconds. |

A rule covers only the purposes it lists. A webhook rule does not authorize
privacy-gateway traffic to the same host. Plain `http` and `grpc` need a rule
that names that scheme.

## Destination checks

The policy resolves the host right before the connection opens. It rejects
loopback, private, link-local, multicast, reserved, unspecified, and cloud
metadata addresses unless a rule's `cidrs` include them. A cloud metadata
address must be listed as a single-address network, for example
`169.254.169.254/32`. If any resolved address is refused, the whole connection
is refused.

The HTTP clients built by the policy connect only to the addresses that passed
the check, while TLS still verifies the configured host name. A DNS answer that
changes between the check and the connection cannot move the socket. These
clients never follow redirects. They also ignore proxy and `.netrc`
environment settings. gRPC channels for remote inference dial the checked
addresses and keep the original name for TLS and `:authority`.

Each logical operation is bound to its destinations and to the first
credential class it used. A retry, redirect, or later attempt cannot reach a
new destination or switch to a different credential class.

## Adapter coverage

| Adapter | Purposes | Decision point | Socket pinning |
| --- | --- | --- | --- |
| `webhooks` | `webhook` | Job submission, then every delivery attempt before the payload is serialized | Pinned client |
| `remote_inference` | `remote_inference` | Transport creation and every inference call; tensor bytes are checked against the budget | Pinned client; gRPC dials checked addresses |
| `smart_backend` (incl. FHIR Bulk) | `smart_token`, `fhir_bulk` | Job submission, then the token, kickoff, status, and file requests | Pinned client |
| `openhim` | `openhim` | Every authentication, registration, and heartbeat request | Pinned client |
| `privacy_gateway` | `privacy_gateway` | Every forwarded prompt, before serialization, with a byte budget | Pinned client |
| `privacy_gateway` (privacy-proxy upstreams) | `privacy_gateway` | Every upstream call (OpenAI-compatible, Decisions and Messages API), before the credential or API key is read or the body is serialized, with a byte budget | Pinned client |
| `tracing` | `trace_export` | Exporter creation and every export batch | Resolution checked before each batch; the OTLP exporter owns the socket |
| `mcp_metadata` | `connector_metadata` | Every metadata fetch and every redirect hop | Pinned connection |

`tests/unit/service/test_egress_adapter_coverage.py` scans the service source
for outbound call sites. It fails when a new site does not use the egress guard
and is not listed as reviewed. Caller-side SDKs (`openmed.service.client`,
`openmed.service.workflow_client`) and the inbound gRPC server are reviewed
exemptions.

## Denials and receipts

A refusal raises `EgressDenied`, which is a `PermissionError` with a stable
`reason_code`. REST routes that receive a refused destination, such as a job
webhook URL or SMART endpoints, return HTTP 403:

```json
{"error": {"code": "egress_denied", "message": "...", "details": {"reason": "no_matching_rule"}}}
```

When a webhook delivery is refused, it stops with `webhook_delivery.error`
set to `egress_denied` and is not retried. When privacy-gateway forwarding is
refused, the request fails with `privacy_gateway_transport_error` and reason
`egress_denied`. When a [privacy-proxy upstream](../service/privacy-proxy.md#remote-upstreams)
call is refused, the proxy returns HTTP 503 with `privacy_proxy_not_configured`
and reason `egress_denied`.

Every decision produces a value-free receipt. It holds the policy version and
digest, mode, stage, decision, reason code, adapter, purpose, data and
credential classes, an opaque destination digest, the destination class, the
rule identifier, the operation identifier, the attempt number, the request
bytes, and the timing. Receipts are logged on the `openmed.service.egress`
logger: denials at `WARNING` and allowed decisions at `DEBUG`. URLs, hosts,
queries, headers, credentials, and payloads are never recorded.
`EgressPolicy.to_safe_dict()` returns a posture summary for deployment checks.
The summary holds the mode, digest, and rule counts per purpose.

## Model-provider egress classes

`openmed.service.model_router` declares each model provider with an API shape
(`openmed_local`, `openai_chat` or `messages`), an endpoint, an optional
credential-file path and a required egress class. The class says where data
sent to the provider can go:

| Class | Endpoint |
| --- | --- |
| `local_only` | None. An in-process runtime with no socket and no credential. |
| `loopback` | `localhost` or a loopback IP literal. |
| `private_network` | A private-range IP literal. |
| `public_internet` | Any other endpoint, including every hostname except `localhost`. |

The class is checked when the provider is declared, without DNS. A hostname is
never resolved, so only `localhost` and IP literals can prove a narrower
class. A provider may declare a wider class than its endpoint needs, but not a
narrower one: a `loopback` provider pointing at a public hostname is refused
with `egress_class_mismatch`. Link-local, cloud-metadata, multicast,
unspecified and reserved literals are refused with
`endpoint_address_not_permitted`.

```python
from openmed.service.model_router import ProviderRegistry

registry = ProviderRegistry.from_declarations(
    [
        {
            "provider_id": "local-deid",
            "api_shape": "openmed_local",
            "egress_class": "local_only",
        },
        {
            "provider_id": "hosted-chat",
            "api_shape": "openai_chat",
            "egress_class": "public_internet",
            "endpoint": "https://llm.example.com/v1/chat/completions",
            "credential_file": "/run/secrets/hosted-chat-key",
        },
    ]
)
provider = registry.get("hosted-chat")
request = provider.to_egress_request(operation_id="op-1")
```

`registry.get` refuses any undeclared id with `provider_not_declared`.
`to_egress_request` returns the `privacy_gateway` request this policy
authorizes for a call to the provider, with the `deidentified_text` data class
and the credential class of its API shape (`bearer` for `openmed_local` and
`openai_chat`, `header` for `messages`), or `None` for a `local_only`
provider. `to_safe_dict()` shows the endpoint as an origin digest and the
credential as `file` or `none`. The URL and the credential path never appear
in it, in `repr` or in errors, and the credential file is never opened.

Decision-model servers are declared the same way with
`"kind": "decision_server"` and the `system_one` or `openai_decisions` API
shape. Their class is `loopback` or `private_network` only, and it is derived
from the loaded backend rather than claimed; see
[Decision-server providers](model-router-operations.md#decision-server-providers).

## Model routes and route decisions

A route table maps each model call to one declared provider and denies
everything else. `RouteTable` holds the declared providers and an ordered list
of routes. Each route names a surface (`proxy`, `gateway`, `mcp` or
`decisions`), the tasks and model aliases it serves, an ordered provider list,
and the most sensitive data class it accepts (`value_free`, `redacted_text` or
`raw_text`). A `models` list of `["*"]` serves every model alias.

```python
from openmed.service.model_router import RouteContext, RouteTable

table = RouteTable.from_mapping(
    {
        "providers": [
            {
                "provider_id": "local-summarizer",
                "api_shape": "openmed_local",
                "egress_class": "local_only",
            }
        ],
        "routes": [
            {
                "route_id": "proxy-summaries",
                "surface": "proxy",
                "tasks": ["summarize"],
                "models": ["summarizer"],
                "providers": ["local-summarizer"],
                "data_class": "redacted_text",
            }
        ],
    }
)
decision = table.resolve(
    RouteContext(
        surface="proxy",
        task="summarize",
        model="summarizer",
        data_class="redacted_text",
    )
)
assert decision.allowed and decision.provider_id == "local-summarizer"
```

`resolve` checks routes in table order and the first route that applies wins:
its surface, one of its tasks and one of its model aliases match the context,
and the request's data class is no more sensitive than the route's. The first
provider of that route serves the call. A context that leaves out its data
class counts as `raw_text`. The same table and context always give the same
decision.

### Task allow-lists

Callers name a model, not a purpose, so every route also declares the tasks
it allows. Tasks come from a closed vocabulary: `chat`, `summarize`,
`extract`, `classify`, `deidentify` and `code_lookup`. A route without a
`tasks` list, or with a task outside the vocabulary, fails to load. A request
names its task in the `x-openmed-task` header; without the header the
surface's default applies (`chat` for `proxy`, `gateway` and `mcp`,
`classify` for `decisions`). `request_task(surface, headers)` returns that
value. A task outside the vocabulary, or one that no route serving the
surface and model alias lists, is denied with `task_not_allowed`, and the task
string is never echoed.

### Route-table files

Operators keep route tables in TOML (or JSON) files. The format is the
registered JSON Schema `model_route_table.schema.json`
(`https://openmed.life/schemas/model_route_table.schema.json`), and
`RouteTable.from_file(path)`, `RouteTable.from_toml(text)` and
`RouteTable.from_mapping(document)` validate every table against it before
any other check. `schema_version` is optional; a table without it is
version 1. Unknown keys are refused.

A table that keeps every call in process:

```toml
schema_version = 1

[[providers]]
provider_id = "local-deid"
api_shape = "openmed_local"
egress_class = "local_only"

[[routes]]
route_id = "proxy-local"
surface = "proxy"
tasks = ["summarize", "extract"]
models = ["*"]
providers = ["local-deid"]
data_class = "raw_text"
```

A table that keeps raw text local and sends redacted chat to one public
provider:

```toml
schema_version = 1

[[providers]]
provider_id = "local-summarizer"
api_shape = "openmed_local"
egress_class = "local_only"

[[providers]]
provider_id = "hosted-chat"
api_shape = "openai_chat"
egress_class = "public_internet"
endpoint = "https://llm.example.com/v1/chat/completions"
credential_file = "/run/secrets/hosted-chat-key"

[[routes]]
route_id = "gateway-chat"
surface = "gateway"
tasks = ["chat"]
models = ["hosted-model"]
providers = ["hosted-chat"]
data_class = "redacted_text"

[[routes]]
route_id = "gateway-local"
surface = "gateway"
tasks = ["chat", "summarize"]
models = ["*"]
providers = ["local-summarizer"]
data_class = "raw_text"
```

A refused table raises `ModelRouteError` with a reason code and the JSON
pointer of the offending field, never its value. A missing `egress_class` on
the second provider fails with `missing_field` at `/providers/1/egress_class`,
and an unknown `fallback` key on the first route fails with `unknown_field`
at `/routes/0/fallback`. Other schema codes are `invalid_type`,
`invalid_value` and `duplicate_value`. Semantic refusals carry a pointer too,
for example `provider_not_declared` at `/routes/0/providers/1` or
`egress_class_mismatch` at `/providers/0/egress_class`. `from_file` reads at
most 1 MiB, picks the parser from the `.toml` or `.json` suffix, and reports
`invalid_toml`, `invalid_json`, `route_table_unreadable` or
`route_table_too_large` without the path or content.

### Check and explain from the CLI

`openmed router check` validates a table offline with the same loader and
prints the effective providers and routes, with endpoint digests instead of
URLs and `file` or `none` instead of credential paths:

```bash
openmed router check routes.toml
openmed router check routes.toml --json
```

It exits 0 for a valid table. For an invalid one it exits 1 and prints the
reason code and JSON pointer (`"valid": false`, `reason_code`, `pointer` with
`--json`).

`openmed router explain` resolves one synthetic call and prints the decision
the router returns: outcome, reason code, route, provider, egress class,
endpoint digest and table digest.

```bash
openmed router explain --surface gateway --task chat --model hosted-model \
  --data-class redacted_text --tripwire-passed routes.toml
```

`--data-class` defaults to `raw_text`, the router's assumption when a caller
does not say what it sends. `explain` also shows whether offline mode is on
(`offline_mode` and `offline_mode_source` in the `--json` context); add
`--offline` to preview how the table resolves in offline mode. `explain`
exits 0 when the call is allowed and 1 when it is denied or the table cannot
be loaded. Neither command echoes the model alias, an endpoint URL, a
credential path or file content.

### Data-class matrix

The provider a route picks must also be allowed to receive the request's data
class. The matrix is fixed:

| Data class | `local_only` | `loopback` | `private_network` | `public_internet` |
| --- | --- | --- | --- | --- |
| `value_free` | allowed | allowed | allowed | allowed |
| `redacted_text` | allowed | allowed | tripwire passed | tripwire passed |
| `raw_text` | allowed | `allow_raw_text = true` | never | never |

Raw text reaches only in-process `local_only` providers, or `loopback`
providers on a route that sets `allow_raw_text = true`. Remote providers
receive redacted text only when the caller reports that the outbound tripwire
passed (`RouteContext(tripwire_passed=True)`). No table can override the
remote rule: a route that accepts `raw_text` and lists a `private_network` or
`public_internet` provider, even as a fallback, fails to load with
`raw_text_to_remote_provider`. A `raw_text` route with a `loopback` provider
and no `allow_raw_text` fails with `allow_raw_text_required`, and
`allow_raw_text` on a route that does not accept `raw_text` fails with
`raw_text_flag_mismatch`. `data_class_denial()` and `route_policy_violation()`
in `openmed.service.model_router.policy` expose the same checks.

### Fallback never widens egress

A route's first provider is its primary. When the primary passes the matrix
but its circuit is open, `resolve` tries the route's other providers in order
and picks the first one that is available, has an egress class no broader
than the primary's, and passes the matrix. Classes rank `local_only` <
`loopback` < `private_network` < `public_internet`, so a `local_only` primary
never fails over to a `loopback`, private-network or public provider, even
when the data class would allow it. An allowed fallback carries
`fallback_selected`, `fallback_reason = "primary_circuit_open"` and
`fallback_from` (the primary's id). When no candidate qualifies, the call is
denied with `no_eligible_fallback`.

Provider health comes from the service circuit breaker in
`openmed.service.resilience`, one breaker per provider:

```python
from openmed.service.model_router import (
    RouteContext,
    RouteTable,
    circuit_availability,
    provider_circuit_key,
)
from openmed.service.resilience import ResilienceManager

table = RouteTable.from_mapping(
    {
        "providers": [
            {"provider_id": "local-a", "api_shape": "openmed_local",
             "egress_class": "local_only"},
            {"provider_id": "local-b", "api_shape": "openmed_local",
             "egress_class": "local_only"},
        ],
        "routes": [
            {"route_id": "proxy-deid", "surface": "proxy",
             "tasks": ["deidentify"], "models": ["*"],
             "providers": ["local-a", "local-b"], "data_class": "raw_text"},
        ],
    }
)
manager = ResilienceManager()
for _ in range(manager.config.failure_threshold):
    manager.record_failure(provider_circuit_key("local-a"))

decision = table.resolve(
    RouteContext(surface="proxy", task="deidentify", model="deid-model"),
    provider_available=circuit_availability(manager),
)
assert decision.reason_code == "fallback_selected"
assert (decision.provider_id, decision.fallback_from) == ("local-b", "local-a")
```

In the service, run each provider call through its breaker,
`manager.execute(provider_circuit_key(decision.provider_id), call)`, so
failures open the circuit.

Availability is read without reserving the half-open recovery probe. Without
`provider_available` every provider counts as available.

### Offline and local-only mode

Offline mode closes egress for the router as it does for the rest of OpenMed.
When `is_local_only()` from `openmed.core.offline` is true
(`OPENMED_OFFLINE=1`, or `local_only` on the config passed as
`resolve(..., config=...)`), only `local_only` and `loopback` providers are
eligible. A winning route whose primary provider is `private_network` or
`public_internet` is denied with `offline_mode`, before the data-class matrix
or fallback is considered, and fallback candidates must also be `local_only`
or `loopback`. A remote primary is not silently swapped for a local provider:
to serve a task offline, list a local route or a local primary for it. No
route, allow flag or config value turns the mode off while `OPENMED_OFFLINE`
is set, and the mode is read on every call.

### Reason codes

There is no implicit default route. `resolve` never raises; it returns a deny
decision with one of these reason codes:

| Reason code | Meaning |
| --- | --- |
| `route_matched` | Allowed: a route applies and its first provider serves the call. |
| `fallback_selected` | Allowed: the primary's circuit is open and a provider no broader than it serves the call. |
| `no_eligible_fallback` | Denied: the primary's circuit is open and no available provider no broader than it passes the matrix. |
| `no_route` | Denied: the table is empty or no route serves the surface, task and model alias. |
| `offline_mode` | Denied: offline or local-only mode is on and the route's provider is not `local_only` or `loopback`. |
| `task_not_allowed` | Denied: the task is outside the vocabulary, or no route serving the surface and alias lists it. |
| `data_class_not_allowed` | Denied: a route serves the call, but none accepts its data class. |
| `raw_text_not_permitted` | Denied: the matrix forbids raw text for the route's provider. |
| `tripwire_not_passed` | Denied: redacted text for a remote provider without a passing tripwire. |
| `invalid_context` | Denied: the surface, data class or model alias is malformed. |

`RouteDecision.to_safe_dict()` holds the outcome, reason code, route id,
provider id, egress class, fallback reason, fallback source and the table
digest. It never holds the model
alias, the task string, the prompt or the response. A table that names an
undeclared provider, repeats a route id or has an empty `tasks`, `models` or
`providers` list is refused at load with a value-free `ModelRouteError`.
Callers adopt route decisions surface by surface; until a surface does, its
existing transport configuration applies.

Operating a route table after it is written, for example shadowing a
challenger provider, is described in
[Model router operations](model-router-operations.md).

## OS-enforced no-egress gate

The policy runs inside the process, so it cannot stop a native library, a child
process, or a raw resolver call. `scripts/security/no_egress_gate.py` checks the
boundary outside the process. It runs a synthetic service workflow inside a
Linux network namespace (`unshare --user --map-root-user --net`) or a container
started with `--network none`. Only loopback exists inside either one.

```bash
python scripts/security/no_egress_gate.py --output no-egress-attestation.json
python scripts/security/no_egress_gate.py --boundary container \
  --container-image openmed-service:local --output no-egress-attestation.json
python scripts/security/no_egress_gate.py --verify no-egress-attestation.json
```

Inside the boundary the gate starts the REST app, with GraphQL mounted, and the
gRPC server on loopback. A deterministic fixture loader built from
`tests/fixtures/security/no_egress_service_workflow.json` stands in for a cached
checkpoint, so the gate downloads no model. The gate then runs these steps:

- analyze, extract, and de-identify over REST, GraphQL, and gRPC;
- an async job, and a webhook that this policy must refuse with `egress_denied`;
- client cancellation of a REST stream and a gRPC stream;
- a Journey store write, a graceful restart, a reopen check, and a shutdown.

Twelve negative controls try to leave the host. They cover IPv4 and IPv6 TCP and
UDP, the system resolver, a raw DNS query, a child interpreter, and raw libc
sockets through `ctypes`. They target documentation addresses (RFC 5737 and
RFC 3849) and a `.invalid` name. A control counts as blocked only when the
kernel reports that no route or address exists. A timeout counts as
inconclusive. Loopback positive controls show that each probe works when a route
exists. The gate also counts the interfaces and routes inside the boundary.

Container mode needs a local image with Python 3.11 or later and the `service`
extra. The gate bind-mounts the checkout read-only and never pulls an image.
You can also set the image with `OPENMED_NO_EGRESS_IMAGE`.

The attestation validates against
`openmed/core/schemas/json/no_egress_attestation.schema.json`. It contains only
case identifiers, statuses, reason codes, counts, digests, the commit, and the
declared `generated_at` timestamp. Its `repro_hash` excludes the fields listed
in `volatile_fields`. The exit codes are:

| Exit | Status | Meaning |
| --- | --- | --- |
| `0` | `passed` | Every negative control was blocked and every workflow case passed. |
| `1` | `failed` | A control was not blocked, the boundary was not isolated, or the workflow or runner failed. |
| `2` | — | Invalid arguments or an unreadable fixture. |
| `3` | `skipped` | The host has no supported mechanism, for example macOS without container mode. This is never a pass. |

The `service-no-egress` job in `.github/workflows/release-gates.yml` runs the
gate in network-namespace mode before the release gates. It uploads the
attestation.

## Migrating

The policy is deny-by-default for the production profile. To keep a webhook,
remote-inference endpoint, SMART server, OpenHIM core, privacy-gateway
endpoint, OTLP collector, or MCP authorization server working, add a rule for
its origin and purpose. Add `allow_credentials` where the adapter sends
credentials. Add `cidrs` where the destination resolves to private addresses.
Webhook URLs and SMART endpoints that no rule allows are rejected when the job
is submitted.
