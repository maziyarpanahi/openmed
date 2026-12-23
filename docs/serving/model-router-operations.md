# Model Router Operations

A route table (see [Service Egress Policy](egress-policy.md#model-routes-and-route-decisions))
decides where each model call may go. This page covers what operators do with a
table once it is written. Every record described here is value-free: it holds
reason codes, route and provider ids, egress classes, counts and digests, never
prompt, completion, endpoint or credential text.

## Shadow challengers

A route can try a new provider on live, redacted traffic before the route is
switched to it. The route names a `challenger` and a `sample_fraction`:

```python
from openmed.service.model_router import RouteTable

table = RouteTable.from_mapping(
    {
        "providers": [
            {
                "provider_id": "summarizer-v1",
                "api_shape": "openai_chat",
                "egress_class": "loopback",
                "endpoint": "http://127.0.0.1:8081/v1/chat/completions",
            },
            {
                "provider_id": "summarizer-v2",
                "api_shape": "openai_chat",
                "egress_class": "loopback",
                "endpoint": "http://127.0.0.1:8082/v1/chat/completions",
            },
        ],
        "routes": [
            {
                "route_id": "proxy-summaries",
                "surface": "proxy",
                "tasks": ["summarize"],
                "models": ["summarizer"],
                "providers": ["summarizer-v1"],
                "data_class": "redacted_text",
                "challenger": {
                    "provider_id": "summarizer-v2",
                    "sample_fraction": 0.05,
                },
            }
        ],
    }
)
```

The table refuses a challenger at load when:

| Reason code | Cause |
| --- | --- |
| `challenger_egress_broader` | The challenger's egress class is broader than the route's first provider (the champion). |
| `challenger_is_champion` | The challenger is the champion itself. |
| `provider_not_declared` | The challenger is not a declared provider. |
| `invalid_value`, `invalid_type`, `missing_field`, `unknown_field` | The `challenger` object does not match the route-table schema, for example a fraction outside `0` to `1` or an unknown key. |
| `invalid_sample_fraction` | The fraction is not a finite number (for example NaN). |

Every refusal carries the JSON pointer of the field, for example
`/routes/0/challenger/provider_id`, never its value. The `challenger` object is
part of the route-table schema (`model_route_table.schema.json`), so
`openmed router check` validates it too.

The data-class matrix only narrows as the egress class widens, so a challenger
no broader than the champion may receive whatever the champion may receive.
`sample_fraction` defaults to `0`, which never calls the challenger. A route
without a challenger keeps the same table digest it had before challengers
existed; adding a challenger or changing its fraction changes the digest.
Route resolution ignores the challenger: the champion always answers.

After the champion has answered, the surface hands the call to
`ShadowRunner.shadow`:

```python
from openmed.compliance.audit_chain import CoreAuditSink
from openmed.service.model_router import RouteContext, ShadowRunner, observe_text


def call_provider(provider, request):
    """Send a redacted request to a declared provider (your transport)."""
    return {"text": "Summary of <<OPENMED_PHI_NAME_0A1B2C3D_000001>>."}


runner = ShadowRunner(table, invoke=call_provider, audit_sink=CoreAuditSink())
context = RouteContext(
    surface="proxy", task="summarize", model="summarizer", data_class="redacted_text"
)
decision = table.resolve(context)
placeholder = "<<OPENMED_PHI_NAME_0A1B2C3D_000001>>"
request = {"messages": [{"role": "user", "content": f"Summarize {placeholder}."}]}
response = call_provider(table.provider(decision.provider_id), request)
runner.shadow(
    decision,
    context,
    request_id="req-0001",
    request=request,
    champion_response=response,
    observe=lambda answer: observe_text(
        answer["text"], request_placeholders={placeholder}
    ),
)
# `response` goes back to the client; the challenger's answer never does.
```

`ShadowRunner.eligibility` returns why a call is or is not shadowed:

| Code | Meaning |
| --- | --- |
| `sampled` | The challenger is called. |
| `not_sampled` | The request id falls outside the sample fraction, or the fraction is `0`. |
| `no_challenger` | The route has no challenger. |
| `raw_text_not_shadowed` | The call carries `raw_text`; only `value_free` and `redacted_text` calls are shadowed. |
| `invalid_request_id` | The request id does not follow the shared `X-Request-ID` grammar. |
| `route_denied` | The decision is a denial, comes from another table, or names a provider other than the route's first. |

Sampling is deterministic: the sample point is a SHA-256 digest of the route id
and the request id, so the same request on the same route is always shadowed or
always not, and the calls sampled at a lower fraction are a subset of those
sampled at a higher one.

The challenger receives the same redacted request object the champion
received. Both responses are reduced to a value-free observation: placeholder
counts (known, unknown, mangled and missing), schema validity, the refusal flag
and upstream-reported token usage. `observe_text` builds one from response
text. The challenger response is then dropped; it is never returned, stored,
logged or attached to an error. A challenger that raises is recorded as
`provider_error`, an observer that fails as `observation_error`, and neither
reaches the caller.

Each comparison is appended to the audit sink, if one is set, under the event
type `openmed.service.model_router.shadow_comparison`. The payload holds the
route id, table digest, a digest of the request id, the data class, the sample
fraction, both provider ids and egress classes, both observations and whether
they agree on placeholder integrity, schema validity and refusal. A sink that
fails is logged with the route id and error type only, and the champion's
answer still stands.

## Route-table versions

Editing a route table in place changes routing with no way back.
`RouteTableStore` keeps every staged table as an immutable, content-addressed
version and routes through one active pointer.

```bash
openmed router stage route-table.toml --store /var/lib/openmed/routes
# staged sha256:4f1c...
openmed router promote sha256:4f1c... --store /var/lib/openmed/routes \
  --audit-chain /var/lib/openmed/route-audit-chain.json
openmed router rollback --store /var/lib/openmed/routes \
  --audit-chain /var/lib/openmed/route-audit-chain.json
openmed router status --store /var/lib/openmed/routes
```

`stage` reads a `.json` or `.toml` file under the same rules as
`openmed router check` (route-table schema first, then the semantic checks),
validates it as a route table and stores its canonical JSON (sorted keys, compact
separators, routes kept in order) as `versions/<sha256>.json`. The version
digest is the SHA-256 of exactly those bytes, so `sha256sum` on the file
reproduces it. Staging never changes routing, and staging the same table twice
returns the same digest. Every command accepts `--json`.

The pointer (`pointer.json`) holds three digests and a transition `sequence`:

| Field | Meaning |
| --- | --- |
| `active` | The version routing uses now. |
| `previous` | The version that was active before the latest transition; after a rollback, the version rolled back from. |
| `last_known_good` | The newest version that was active and was not rolled back from. A promote treats the version it replaces as known good. |

`promote <digest>` activates a stored version. `rollback` activates
`last_known_good`, so promote then rollback restores the previous digest
exactly. A rollback refuses when there is no known good version or it is
already active, so rolling back twice never returns to the version that was
rolled back from. Roll back, rather than promote over a version, when you know
a version is bad.

Before any transition the store re-reads the target version, checks its bytes
against its digest and validates it as a route table. A version that fails is
never activated and the pointer is left byte-for-byte unchanged. The pointer is
replaced atomically (a temporary file in the same directory and `os.replace`),
and the in-process active snapshot is swapped as one reference, so a reader
sees either the old table or the new one, never a mix. A service reads the
active table with `RouteTableStore.active()`; `active(refresh=True)` picks up a
transition made by another process. The store expects one writer process at a
time.

Each transition is appended to the audit sink before the pointer moves, under
the event type `openmed.service.model_router.route_table_transition`, with the
action, sequence, the from, to, previous and last known good digests, and the
route-table digest decisions will carry. On the command line, `--audit-chain`
names a core audit-chain file (created when missing) that `openmed audit
verify-chain` checks. If the sink refuses, the transition does not happen.
A table file that cannot be read exits 2 with the same codes as
`openmed router check` (`unsupported_route_table_format`,
`route_table_unreadable`, `route_table_too_large`, `invalid_toml`,
`invalid_json`), or `invalid_document` when it does not hold one object.
Other refusals exit 1 with one of these codes:

| Reason code | Cause |
| --- | --- |
| `invalid_route_table` | The table fails validation; the message adds the table's own reason code and JSON pointer, for example `(missing_field at /providers/1/egress_class)`. |
| `invalid_document` | The file or stored version is not a JSON object. |
| `invalid_digest` | The digest is not `sha256:` followed by 64 lower-case hex digits. |
| `version_not_found` | No stored version has that digest. |
| `version_digest_mismatch` | A stored version's bytes no longer hash to its digest. |
| `already_active` | The version is already active. |
| `no_rollback_target` | There is no last known good version to return to. |
| `invalid_pointer` | `pointer.json` is malformed. |
| `audit_unavailable` | The audit sink refused, or the audit-chain file does not load or verify. |
| `store_unavailable` | The store directory cannot be read or written. |

## Route budgets

Principal throttling caps what one caller may send. A route budget caps what
one route may send to its provider, whoever the callers are. A route carries a
`budget` with a window and at least one cap:

```json
{
  "route_id": "proxy-summaries",
  "surface": "proxy",
  "tasks": ["summarize"],
  "models": ["summarizer"],
  "providers": ["summarizer-v1"],
  "data_class": "redacted_text",
  "budget": {
    "window_seconds": 60,
    "max_requests": 600,
    "max_input_chars": 2000000,
    "max_tokens": 400000
  }
}
```

| Field | Meaning |
| --- | --- |
| `window_seconds` | Window length; a positive number. |
| `max_requests` | Most admitted requests per window. |
| `max_input_chars` | Most redacted input characters per window. |
| `max_tokens` | Most upstream-reported tokens per window. Tokens are known only after a call, so the route closes once recorded tokens reach the cap. |

The `budget` object is part of the route-table schema, so `openmed router
check` validates it. A budget with no cap, a non-positive cap or window, a
non-integer cap or an unknown field fails table validation with the schema
reason code and the field's JSON pointer (for example `invalid_value` at
`/routes/0/budget/max_requests`); a non-finite window fails with
`invalid_budget`. A route without a budget keeps the same table digest it had
before budgets existed.

`RouteBudgetLedger` keeps the counters in process, in fixed windows of
`window_seconds` on an injected clock (`time.monotonic` by default):

```python
from openmed.service.model_router import RouteBudgetLedger

ledger = RouteBudgetLedger(table, on_event=print)
decision = ledger.admit(table.resolve(context), input_chars=len(redacted_text))
if decision.allowed:
    response = call_provider(table.provider(decision.provider_id), redacted_text)
    ledger.record_usage(decision, tokens=response_usage_tokens)
```

`admit` runs before the provider. It returns the same decision when the call
fits and counts it. When a cap would be exceeded it returns a deny decision on
the same route with reason code `budget_exceeded`, and the provider is never
called. A decision from another table, or an input size that is not a
non-negative integer, is denied with `invalid_context`. Denials, unbudgeted
routes and non-decisions pass through unchanged, and `admit` never raises, so a
data-class, task, offline or fallback denial from `resolve` stays as it was. A
call that fails over to another provider on the same route still counts
against that route's budget.
`record_usage` adds the tokens the upstream reported to the route's current
window. `usage(route_id)` returns the current window's counts.

Each denial emits a `BudgetEvent` to `on_event` and to the
`openmed.service.model_router.budgets` logger: the kind (`denied`), the route
id, the exhausted dimension (`requests`, `input_chars` or `tokens`), the cap,
the amount already used and the amount requested. Events never hold text,
model aliases or endpoints. Counters are per process; budgets shared across
replicas are later scale-out work.

## Decision-server providers

A decision server (see
[Local decision servers](../api/fixed-option-decisions.md#local-decision-servers))
is declared in the route table like any other provider, with
`"kind": "decision_server"`, the `system_one` or `openai_decisions` API shape
and the model fields the backend records:

```json
{
  "providers": [
    {
      "kind": "decision_server",
      "provider_id": "local-decider",
      "api_shape": "system_one",
      "egress_class": "loopback",
      "endpoint": "http://127.0.0.1:8000/v1/systemone",
      "model_id": "vllm-sr/d3-mini",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "license_id": "Apache-2.0"
    },
    {
      "kind": "decision_server",
      "provider_id": "gpu-decider",
      "api_shape": "openai_decisions",
      "egress_class": "private_network",
      "endpoint": "http://10.24.8.9:8000/v1/decisions",
      "model_id": "synthetic-org/decider-4b",
      "revision": "89abcdef0123456789abcdef0123456789abcdef",
      "license_id": "Apache-2.0",
      "contains_phi": false
    }
  ],
  "routes": [
    {
      "route_id": "decisions-on-host",
      "surface": "decisions",
      "tasks": ["classify"],
      "models": ["vllm-sr/d3-mini"],
      "providers": ["local-decider"],
      "data_class": "raw_text",
      "allow_raw_text": true
    },
    {
      "route_id": "decisions-on-gpu-host",
      "surface": "decisions",
      "tasks": ["classify"],
      "models": ["synthetic-org/decider-4b"],
      "providers": ["gpu-decider"],
      "data_class": "redacted_text"
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `endpoint` or `unix_socket` | Exactly one: an `http` or `https` URL, or an absolute socket path (with an optional request `path`). |
| `model_id`, `revision`, `license_id` | Required; recorded in the backend identity. `license_sha256` and `served_model` are optional. |
| `contains_phi` | Whether requests may hold PHI. `true` by default, which requires `loopback`. |
| `credential_file` | Optional bearer key file, read only when the provider is loaded. |

The egress class is checked when the table loads: a Unix socket, `localhost`
and loopback literals are `loopback`, private literals and other hostnames are
`private_network`, and `public_internet` is refused with
`egress_class_not_permitted`. A declared class the endpoint cannot have fails
with `egress_class_mismatch`, and a `private_network` provider without
`"contains_phi": false` fails with `phi_requires_loopback`. These refusals
carry the field's JSON pointer, as every table refusal does.

`load_decision_provider(spec)` then builds the `DecisionServerBackend` and
derives the egress class from the backend's scope (`loopback` and
`unix_socket` are `loopback`, `private_network` is `private_network`), so the
class is proven, not claimed. A `loopback` provider whose `localhost` resolves
to a private address, or a private hostname that resolves to loopback, is
refused with `egress_class_mismatch`. A `private_network` declaration approves
exactly its own origin; offline mode and other endpoint-policy refusals fail
with `decision_endpoint_refused` and the static endpoint reason. In-process
backends such as `DETERMINISTIC_DECISION_BACKEND` register with
`local_decision_provider(provider_id, backend)` as `local_only` providers
declared with the `openmed_local` API shape.

`route_decision_backend(provider, table)` wraps the backend so every call is
routed first, on surface `decisions` with task `classify` and the backend's
model id as the alias:

```python
from openmed.service.model_router import (
    RouteTable,
    load_decision_provider,
    route_decision_backend,
)
from openmed.structured import decide

table = RouteTable.from_file("routes.json")
provider = load_decision_provider(table.provider("gpu-decider"))
backend = route_decision_backend(provider, table)
result = decide(request, backend=backend)
```

A provider that may receive PHI resolves with the `raw_text` data class, so
the data-class matrix decides as for any provider. A provider declared with
`"contains_phi": false` resolves with `redacted_text` only after an
independent safety sweep finds nothing in the input, instructions, options,
option descriptions and score levels; the route context then carries a passing
tripwire. A request that trips the sweep is denied with
`safety_sweep_tripped`, and a request with media is denied with
`unswept_media`, because media cannot be swept for text identifiers. A sweep
that raises counts as tripped.

Any denial raises `DecisionRouteDeniedError` before a socket opens, and
`decide` returns a typed `failure` with the code `decision_route_denied`. The
error's `reason_code` is the route reason (`no_route`, `offline_mode`,
`data_class_not_allowed` and the others), `provider_not_declared`,
`egress_class_mismatch` when the table declares the provider with another
class, or `provider_not_routed` when the route names another provider. The
error and its log record hold the reason code, provider id, route id and table
digest only. The backend's own endpoint policy still applies to every call: a
route can only narrow where a decision request goes.

The service and MCP surfaces route decisions when a table is configured. Set
`app.state.route_table` (and `app.state.decision_provider_id` when the table
names the configured `decision_backend` by something other than its
`identity.backend_id`); `/v1/decisions`, the OpenAI-compatible decisions route
and `/v1/systemone` then resolve before the backend is called. For MCP, pass
`route_table=` and `decision_provider_id=` to `create_mcp_server`. Without a
table, decisions behave as before.
