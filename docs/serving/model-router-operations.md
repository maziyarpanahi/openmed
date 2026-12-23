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
