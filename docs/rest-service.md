# REST Service

OpenMed's FastAPI service provides shared model reuse, explicit model unloading,
streaming PII extraction, asynchronous jobs, privacy-gateway egress, and SMART
Backend Services ingestion. The generated OpenAPI document is the source of
truth for exact request and response schemas. Its current public operations are:

- `GET /health`
- `GET /livez`
- `GET /readyz`
- `GET /models/loaded`
- `GET /v1/capabilities`
- `GET /v1/journey/resources`
- `POST /models/unload`
- `POST /analyze`
- `POST /ground`
- `POST /brief`
- `POST /profile`
- `POST /pii/extract`
- `POST /pii/extract/stream`
- `POST /pii/deidentify`
- `POST /pii/deidentify/stream`
- `POST /fhir/smart-backend/ingestions`
- `GET /fhir/smart-backend/ingestions/{job_id}`
- `GET /fhir/smart-backend/ingestions/{job_id}/summary`
- `POST /jobs`
- `GET /jobs/{job_id}`
- `POST /privacy-gateway/complete`
- `POST /v1/decisions`
- `POST /v1/systemone`
- `POST /omop/load`
- `POST /cohort/resolve`
- `POST /v1/workflows/preflight`
- `POST /v1/workflows/preview`
- `POST /v1/workflows/status`
- `POST /v1/workflows/review-receipts`
- `POST /v1/workflows/cancel`

The opt-in `GET /metrics` route is intentionally excluded from the generated
schema and returns `404` unless metrics are enabled. The authenticated
`/service/metadata` operator route is excluded the same way; see
[service metadata](#get-servicemetadata). The operator `/v1/compatibility`
route is also excluded from the generated schema; it publishes the value-free
upgrade contract described in [Zero-Downtime Upgrades](deploy/upgrades.md).

Swagger UI (`/docs`), ReDoc (`/redoc`), and the live `/openapi.json` are served
only in the `dev` profile. Other profiles do not register them; the committed
`docs/api/openapi.json` is the published contract. See
[API Docs and Service Metadata](serving/authentication.md#api-docs-and-service-metadata)
for the authenticated `OPENMED_SERVICE_OPENAPI_ENABLED` opt-in.

The service includes stricter request validation, shared model/pipeline reuse,
optional startup preload, bounded warm-pool residency, model keep-alive
controls, optional no-PHI OpenTelemetry tracing, and a consistent application
error envelope.

For ready-to-run `curl` and Python `requests` snippets covering the common
calls, see the task-oriented [REST API Recipes](rest-recipes.md) page.
For versioned, policy-scoped Journey resource pagination, see the
[Journey Resources API](api/journey-resources.md) guide.

For large de-identification batches that should not hold a client connection
open, use [Async REST Jobs & Webhooks](serving/async-jobs.md).

## Run Locally

Install the service dependencies:

```bash
uv pip install -e ".[hf,service]"
```

Start the API server:

```bash
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Keep this loopback bind for local use. Before exposing the service on a network,
configure [authentication](serving/authentication.md), TLS at the ingress or
reverse proxy, and an exact trusted-host allowlist.

### Service settings

The service loads every setting once, at startup, through
`openmed.service.settings.ServiceSettings`. It reads the environment, an
optional JSON settings file named by `OPENMED_SERVICE_SETTINGS_FILE` (the
environment overrides it, and it must not hold secrets) and the mounted secret
files named by `*_FILE` settings. Every setting is checked against the
[environment variable reference](configuration/environment-variables.md):
an unknown `OPENMED_SERVICE_*` name, a value outside its declared type or
bounds, two settings that conflict, or an unusable secret file stops startup
with `ServiceSettingsError`. The error lists setting names and reason codes,
and suggests the closest declared name for a typo; it never repeats a value or
a path.

Run `openmed config service-check` to see the same findings without starting
the service. It never opens configured files. In Python, load the settings
once and pass them to the app:

```python
from openmed.service.app import create_app
from openmed.service.settings import ServiceSettings

settings = ServiceSettings.load()
app = create_app(settings=settings)
```

Sections follow the module that owns each setting, so
`OPENMED_SERVICE_BATCH_MAX_SIZE` is `settings.runtime.batch_max_size` and
`OPENMED_SERVICE_AUTH_ENABLED` is `settings.auth.enabled`. The
[environment variable reference](configuration/environment-variables.md#service-settings-sections)
lists every section and its fields.
`settings.to_safe_dict()` omits secrets and file paths and keeps only the
origin of URL settings, so it is safe to log.

The app builds its model runtime (batching, coalescing, throttling, admission,
resilience, shutdown and stream bounds) from these settings when it starts, so
changing the environment after `create_app()` has no effect on that app. Use
`ServiceRuntime.from_settings(settings)` to build the same runtime yourself.
Authentication, mutual TLS and the live API docs come from the same snapshot,
and the loader refuses `OPENMED_SERVICE_AUTH_ENABLED=true` without an API-key,
JWKS or mTLS source, and `OPENMED_SERVICE_MTLS_ENABLED=true` without a CA
bundle. Tracing, the `/metrics` flag, access logs, request-body and connection
bounds, async jobs, bulk data roots and the CORS and trusted-host allowlists
come from it too, through builders such as
`service_tracing_from_settings(settings)` and
`request_limits_from_settings(settings)`; the reference launcher
(`python -m openmed.service.logging`) validates every setting before it starts
the server.

## Experimental multimodal preflight

The single-asset `POST /experimental/multimodal/preflight` route is absent from
both routing and runtime OpenAPI unless explicitly enabled. Opt in locally:

```bash
OPENMED_SERVICE_EXPERIMENTAL_MULTIMODAL_PREFLIGHT=1 \
  python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

An embedding host can instead call
`create_app(experimental_multimodal_preflight=True)`; explicit `False` overrides
the environment. Unset, `0`, or `false` disables the route; `1` or `true` enables
it. Other flag values fail configuration without echoing their contents. The
committed [OpenAPI catalog](api/openapi.json) lists this opt-in operation under
`x-openmed-experimental-paths`, with `x-experimental: true` and
`x-enabled-by-default: false`. Its main `paths` map describes the default service
for existing clients. An enabled running app includes the route in its normal
OpenAPI `paths`; the default running app omits it.

Send raw bytes as `Content-Type: application/octet-stream`. Supply exactly one
`X-OpenMed-Manifest` header containing a strict
[asset manifest](multimodal/asset-manifests.md) JSON object, at most 8192 UTF-8
bytes. Unknown fields, duplicate JSON keys, duplicate headers, paths, free-text
metadata and malformed values are rejected. Use a caller-generated opaque
`asset_id`, never a filename or patient identifier. This transport avoids
multipart upload spooling and requires no upload dependency.

For example, this caller builds a manifest for a synthetic PNG prefix in memory:

```python
import hashlib
import json
import requests

payload = b"\x89PNG\r\n\x1a\n" + b"synthetic"
manifest = {
    "asset_id": "synthetic-asset-1",
    "media_type": "image/png",
    "sha256": hashlib.sha256(payload).hexdigest(),
    "byte_size": len(payload),
    "width": 8,
    "height": 8,
}
response = requests.post(
    "http://127.0.0.1:8080/experimental/multimodal/preflight",
    headers={
        "Content-Type": "application/octet-stream",
        "X-OpenMed-Manifest": json.dumps(manifest),
    },
    data=payload,
    timeout=30,
)
response.raise_for_status()
assert response.json()["status"] == "accept"
```

A successful transport returns HTTP 200 with the exact bytes from
`preflight_asset(manifest, payload).to_json()`, using the core desktop-v1 limit
profile. This includes ordinary `abstain` reports: HTTP 200 does not mean asset
acceptance. In particular, the current PDF manifest cannot express raster pixel
budgets, so PDF can abstain with `insufficient_metadata`; REST preserves that
result. Preflight checks declarations, a bounded media signature and integrity;
it does not decode, redact, validate clinical content or qualify a provider.

Errors use the existing `{"error":{"code":...,"message":...,"details":...}}`
envelope, without input or exception details:

| HTTP | Code | Trigger |
| --- | --- | --- |
| 413 | `request_size_exceeded` | Global `OPENMED_SERVICE_MAX_REQUEST_BYTES` ceiling |
| 413 | `payload_too_large` | Route body ceiling (`max_request_body_bytes` factory override) |
| 400 | `request_size_invalid` | Invalid declared request length |
| 415 | `unsupported_media_type` | Transport is not raw octet-stream |
| 422 | `malformed_manifest` | Missing, duplicate, oversized or invalid manifest header |
| 422 | `byte_count_mismatch` | Declared byte count differs from received source |
| 422 | `sha256_mismatch` | Source digest differs from the manifest |

Both body ceilings apply before preflight, including chunked bodies and bodies
with incorrect `Content-Length`. The smaller ceiling wins. Source bytes remain
in memory for the request; the adapter writes no temporary files, caches or
artifacts. It loads no models, calls no providers and adds no network calls.
The route follows existing service authentication settings and requires
`pii:read` when authentication is enabled. Its service access
logs contain only the fixed route, outcome and controlled reason codes, in both
JSON and plain formats. Caller request IDs are replaced with generated IDs for
this route, so failure responses and logs cannot echo identifier-bearing header
values. Configure ingress/client logging separately to avoid recording headers
or bodies.

This experimental adapter is REST-only. Batch preflight, inference, SDK changes,
authentication policy changes and autonomous clinical action are outside this
surface. The report is non-diagnostic; any later consequential workflow must
obtain explicit reviewer confirmation before acting on its outputs.

With `OPENMED_PROFILE` unset the service runs under the production
[security profile](serving/security-profile.md): until authentication is
configured, `/readyz` reports `security_profile_invalid` and other routes answer
`503`. For local exploration, prefix these commands with `OPENMED_PROFILE=dev`.
Run `openmed service preflight` to see which controls a configuration passes.

The reference launcher configures `StructuredJsonLogFormatter` for
`openmed.service.access` and disables `uvicorn.access`. It emits exactly one
structured record per request (method, route template, status, duration,
request id), with no raw target/query string or client address.
`OPENMED_SERVICE_LOG_LEVEL=off` suppresses those records too. Custom ASGI
launchers must disable raw access logs (Uvicorn: `--no-access-log`) and configure
the structured logger explicitly; otherwise rejected URLs may expose PHI.

### Request IDs

Every response carries an `X-Request-ID` header. The same value is the
`error.request_id` in application error envelopes, the access-log `request_id`
field and the `openmed.request_id` span attribute. The service keeps an inbound
`X-Request-ID` only when the whole value matches `^[A-Za-z0-9_.:-]{1,128}$`:
1 to 128 ASCII letters, digits, `_`, `.`, `:` or `-`. It replaces any other
value with a random UUID: empty, longer than 128 characters, non-ASCII, or
containing whitespace, CR/LF, commas, semicolons, slashes or other separators.
The request is not rejected, and no part of the replaced value is echoed,
logged or recorded on a span. Request IDs are correlation metadata only; use
opaque values and never put patient identifiers or other sensitive data in
them.

The grammar is defined once in `openmed.service.request_id` and shared by the
other request-ID boundaries:

- The privacy proxy rejects a non-conforming `X-Request-ID` with `400` and
  reason `request_id_invalid`, without echoing it.
- The privacy gateway and the outbound and inbound privacy filters reject a
  non-conforming `request_id` argument.
- `OpenMedClient` raises `ValueError` before sending a non-conforming
  `request_id`, and ignores a non-conforming `X-Request-ID` response header.

Governed workflow routes keep only the narrower `req_` plus 32 lowercase hex
digits or lowercase UUID forms; see [Governed workflows](#governed-workflows).

### Served-model policy

Set `OPENMED_SERVICE_SERVED_MODELS` to the comma-separated model ids or registry
keys that network clients may select. Requests cannot select filesystem paths,
home-relative names or undeclared Hub ids. Rejection occurs before loader/path
inspection and returns `422 model_not_served` without echoing the value. REST,
GraphQL, gRPC, async jobs, bulk/SMART and the privacy gateway use this shared
runtime policy; Python-library and CLI model selection remain unchanged.

Without an explicit set, the served ids are the documented defaults
`disease_detection_superclinical` and
`OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`, configured public preload ids,
and the profile's public PII model id. `/models/loaded` includes `served_models`
and a value-free `model_policy` self-check input. Production without an explicit
set reports `served_models_not_explicit`; declare the intended set before
deployment. This selection boundary does not authorize model acquisition:
operators must separately provision the approved models and network policy.

## Postman Collection

A ready-to-import [Postman collection](api/openmed.postman_collection.json)
(`docs/api/openmed.postman_collection.json`) ships with one example request per
endpoint group so you can exercise the API without writing any client code.
Import it into Postman (or any tool that reads the Postman v2.1 schema), then set
the `base_url` collection variable to your server (it defaults to
`http://127.0.0.1:8080`, matching the Python client's safe loopback default).
Use an `https://` base URL for every non-loopback deployment; never send
credentials or clinical data over plaintext HTTP. For an authenticated
deployment, configure
collection-level authorization in Postman or add either an `X-API-Key` header or
an `Authorization: Bearer <token>` header. The collection intentionally stores
no credentials. Every example body uses synthetic clinical text only — no real
PHI. Keep those bodies synthetic because real patient text can persist in
Postman history, console output, shared workspaces, exports, or screenshots.

Before polling, copy the identifier returned by the async-job or SMART-ingestion
POST request into `job_id`. The SMART request leaves
`{{smart_private_key_pem}}` unresolved on purpose. Define it only in a secure
local-client environment; in Postman, the secure variable can be backed by
Local Vault. Escape PEM newlines as `\n` for the JSON body, and never replace
the reference with a real key in a saved or exported collection.

## Python Client

The service extra includes the typed sync client and its `httpx` dependency:

```bash
uv pip install -e ".[hf,service]"
```

Use `OpenMedClient` against a running service:

All patient-like content in the examples below is synthetic. Do not paste real
patient text, reversible mappings, or credentials into documentation, issues,
logs, or screenshots.

```python
from openmed.service.client import OpenMedAPIError, OpenMedClient

with OpenMedClient("http://127.0.0.1:8080", timeout=300.0) as client:
    result = client.analyze(
        "Patient started imatinib for CML.",
        model_name="disease_detection_superclinical",
    )
    pii = client.extract_pii("Paciente: Maria Garcia", lang="es")
    redacted = client.deidentify(
        "Paciente: Maria Garcia",
        method="mask",
    )
    llm = client.privacy_gateway(
        "Patient Maria Garcia called 555-0100.",
        confidence_threshold=0.9,
    )
    loaded = client.loaded_models()
```

The client also exposes `ground()`, `profile()` and `resolve_cohort()` using
the committed REST request fields. Grounding stays offline by default; the
operator must provision the selected vocabulary snapshots. Profiling and
cohort resolution send supplied JSONL content, never a server-side filename.

```python
from openmed.service.client import ConceptAncestorRequest, OpenMedClient


def review_synthetic_batch(records_jsonl, reviewed_phenotype):
    # The caller supplies a validated phenotype mapping and synthetic JSONL.
    with OpenMedClient("http://127.0.0.1:8080") as client:
        grounded = client.ground(
            "type 2 diabetes", systems=["icd10cm"], top_k=3, offline=True
        )
        quality = client.profile(
            records_jsonl, completeness_floor=0.9, required_fields=["condition"]
        )
        cohort = client.resolve_cohort(
            reviewed_phenotype,
            records_jsonl,
            concept_ancestors=[ConceptAncestorRequest(201826, 443238)],
            required_fields=["condition"],
        )
    return grounded, quality, cohort
```

All three calls accept an opaque `request_id` and use the same
`OpenMedAPIError` handling as the existing methods. The request dataclasses
`GroundRequest`, `ProfileRequest`, `CohortResolveRequest` and
`ConceptAncestorRequest` describe their typed wire payloads. Treat returned
grounded content as protected and cohort matches as review aids, not clinical
actions; do not log patient text or records.

Python OpenAPI coverage is explicit: every committed path must have a method
or an entry in `CLIENT_OPENAPI_EXCLUSIONS`. The deliberately excluded paths are:

- `/health`, `/livez`, `/readyz`: operator-owned deployment probes.
- `/omop/load`: explicit direct REST bulk-loading workflow.
- `/pii/deidentify/stream`: no sync de-identification-stream wrapper yet.
- `/jobs`, `/jobs/{job_id}`: no sync asynchronous-job lifecycle wrapper yet.
- `/fhir/smart-backend/ingestions`,
  `/fhir/smart-backend/ingestions/{job_id}` and
  `/fhir/smart-backend/ingestions/{job_id}/summary`: operator-managed SMART
  ingestion workflows.

The coverage test rejects a newly added OpenAPI path until it is implemented
or deliberately documented in this list and the exclusion map.

Non-2xx responses raise `OpenMedAPIError` with the service error `code`,
`message`, optional `details`, HTTP status, and any conforming `X-Request-ID`
returned by the service or proxy (see [Request IDs](#request-ids)):

```python
try:
    client.unload_model("disease_detection_superclinical")
except OpenMedAPIError as exc:
    print(exc.status_code, exc.code, exc.message, exc.request_id)
```

## Static OpenAPI Spec

The committed OpenAPI document lives at `docs/api/openapi.json`. Regenerate it
after changing REST routes, request schemas, response schemas, or service
metadata:

```bash
.venv/bin/python scripts/export_openapi.py
```

The export command imports `openmed.service.app.create_app()`, calls
`app.openapi()`, stamps `info.version` from `openmed.__version__`, and writes
deterministic JSON with sorted keys. The unit test suite includes a drift guard
that compares the committed artifact byte-for-byte against a fresh in-memory
export.

Optional profile selection (defaults to `prod`):

```bash
OPENMED_PROFILE=dev python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

The `dev` profile also serves the interactive API docs at `/docs` and `/redoc`
and reports `version` and `profile` from `/health`.

## Browser and Host Allowlists

The service is strict by default:

- CORS is off unless `OPENMED_SERVICE_CORS_ORIGINS` is set. Cross-origin
  browser requests are not granted `Access-Control-Allow-Origin` by default.
- Trusted host checking is always on. `OPENMED_SERVICE_TRUSTED_HOSTS` defaults
  to `localhost,127.0.0.1,[::1]`, so loopback clients pass and unexpected Host
  headers are rejected with the standard error envelope.

Both variables accept comma-separated allowlists. CORS origins must be exact
scheme/host/port origins and cannot use wildcards. Setting
`OPENMED_SERVICE_TRUSTED_HOSTS` replaces the loopback default, so include every
host the service should accept.

Trusted-host validation runs first, then CORS, then authentication, all before
any request body is read. Preflights therefore succeed without credentials, and
`401`, `403`, `413` and `429` responses to allowed origins keep their CORS
headers. Allowed origins may send `X-OpenMed-Priority`; with authentication
enabled they may also send `Authorization` and `X-API-Key`. `X-Request-ID` and
`Retry-After` are exposed to browser code. See
[REST Authentication](serving/authentication.md#middleware-order).

Example browser front-end configuration:

```bash
OPENMED_SERVICE_CORS_ORIGINS=http://localhost:5173 \
OPENMED_SERVICE_TRUSTED_HOSTS=127.0.0.1,localhost \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

For a reverse proxy in front of the service, configure the public browser
origin and the host header forwarded to Uvicorn:

```bash
OPENMED_SERVICE_CORS_ORIGINS=https://clinic-ui.example.com \
OPENMED_SERVICE_TRUSTED_HOSTS=api.example.com \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Optional shared model preload at startup:

```bash
OPENMED_SERVICE_PRELOAD_MODELS=disease_detection_superclinical,OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`OPENMED_SERVICE_PRELOAD_MODELS` is a comma-separated list of registry aliases or full Hugging Face ids. Empty entries are ignored and duplicates are removed.

Optional warm-pool resident model limit:

```bash
OPENMED_SERVICE_PRELOAD_MODELS=disease_detection_superclinical \
OPENMED_SERVICE_MAX_RESIDENT_MODELS=2 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`OPENMED_SERVICE_MAX_RESIDENT_MODELS` bounds how many models remain resident in the shared warm-pool. When the limit is exceeded, the least-recently-used idle model is unloaded. Omit it for unbounded resident model caching.

Optional default model keep-alive:

```bash
OPENMED_SERVICE_KEEP_ALIVE=10m python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`OPENMED_SERVICE_KEEP_ALIVE` accepts seconds as a number or duration strings such as `30s`, `5m`, `1h30m`, or `1d`. Omit it for indefinite caching, use `0` for unload-after-request behavior, or use request-level `keep_alive` to override the default for one call.

Optional request text cap:

```bash
OPENMED_SERVICE_MAX_TEXT_LENGTH=250000 python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`OPENMED_SERVICE_MAX_TEXT_LENGTH` caps the `text` field accepted by `/analyze`,
`/ground`, `/pii/extract`, `/pii/extract/stream`, `/pii/deidentify`,
`/pii/deidentify/stream`, `/jobs`, and `/privacy-gateway/complete`. The default
is `1,000,000` characters. Oversized requests return the standard `422`
validation envelope; split larger documents client-side or route them through
batch processing.

Optional privacy-gateway egress endpoint:

```bash
OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT=https://llm-proxy.example.com/complete \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`POST /privacy-gateway/complete` resolves a model-router decision before it
calls any transport. The decision uses the `gateway` surface, the task named by
the `x-openmed-task` header (`chat` when the header is absent), the model alias
`privacy-gateway` and the `redacted_text` data class. The gateway calls the
transport only after its outbound tripwire found nothing in the redacted
prompt, so the decision is made with `tripwire_passed=True` and may pick a
`private_network` or `public_internet` provider. The transport comes from the
first of these that is configured:

1. `app.state.model_route_table`, a `RouteTable` (see
   [egress policy](serving/egress-policy.md#model-routes-and-route-decisions)).
   `app.state.model_route_transports` maps provider ids to transports. An
   `openmed_local` provider with an endpoint and no credential file gets the
   built-in HTTP transport. These providers share the runtime's circuit
   breakers: every call is recorded under the provider id, and when a route's
   first provider has an open circuit the next listed provider whose egress
   class is no broader serves the call.
2. An explicit `app.state.privacy_gateway_transport` callable, routed as the
   `local_only` provider `injected-transport`.
3. `OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT`, translated into the single
   `public_internet` provider `legacy-privacy-gateway`. Its route accepts only
   redacted text, so existing deployments keep working under the most
   restrictive egress assumption.

The injected and legacy routes serve every task. With none of them configured,
the endpoint returns `503 privacy_gateway_not_configured` with reason
`missing_external_endpoint`. A denied route returns the same status and code
with the router's reason, for example `no_route`, `task_not_allowed`,
`offline_mode` (`OPENMED_OFFLINE` or `local_only` is on and the provider is not
`local_only` or `loopback`), `no_eligible_fallback`, `data_class_not_allowed`,
`provider_transport_missing`, `provider_not_declared`, or a provider reason
such as `endpoint_address_not_permitted` for a legacy endpoint that cannot be
declared. It makes no network call and runs no detector.

Every decision, allowed or denied, is appended to the gateway's audit chain
(`app.state.privacy_gateway_audit_trail`) as a value-free
`model_route.decision` event before any transport is called; see
[route decisions on the audit chain](service/privacy-proxy.md#route-decisions-on-the-audit-chain)
for its fields. The service retries a failed gateway operation, so a request
can leave one decision event per attempt; every attempt carries the same
`request_digest`. An allowed decision that cannot be recorded is refused with
reason `route_audit_unavailable`. The MCP privacy-gateway tool resolves the
same decision but keeps no audit chain, so it records no decision event.

The request body never accepts an arbitrary URL. The gateway redacts locally,
forwards only the redacted prompt, keeps the placeholder map in process memory
for that request, runs an independent outbound tripwire scan, and records only
PHI-free audit events on the core audit chain.

Optional dynamic request batching:

```bash
OPENMED_SERVICE_BATCHING_ENABLED=true \
OPENMED_SERVICE_BATCH_MAX_SIZE=8 \
OPENMED_SERVICE_BATCH_MAX_WAIT_MS=25 \
OPENMED_SERVICE_BATCH_HIGH_WATERMARK=256 \
OPENMED_SERVICE_BATCH_LOW_WATERMARK=128 \
OPENMED_SERVICE_BATCH_MAX_QUEUE_WAIT_MS=1000 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Dynamic batching is off by default. When enabled, `/pii/extract` groups
compatible requests and dispatches them through the PII batch helper; models
with true batch backends get one backend batch, while model families whose
batch helper falls back to per-text analysis still preserve per-request results.
`/analyze` uses one backend pipeline call for compatible requests with
`sentence_detection=false`; requests that need sentence segmentation or other
non-batch-compatible settings are still coalesced but executed independently.
`OPENMED_SERVICE_BATCH_MAX_SIZE` must be a positive integer.
`OPENMED_SERVICE_BATCH_MAX_WAIT_MS` is a non-negative wait window in
milliseconds. Bounded admission, high/low-watermark hysteresis, maximum queue
waits, `503` responses with `Retry-After`, and aggregate metrics are described
in [`Serving Backpressure`](serving/backpressure.md).

Optional request coalescing:

```bash
OPENMED_SERVICE_COALESCING_ENABLED=true \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Request coalescing is off by default. When enabled, identical concurrent
`/analyze`, `/pii/extract`, and `/pii/deidentify` requests share one in-flight
model computation keyed by endpoint, normalized text, and request options. The
single result, or the leader error, is fanned out to all joined waiters. This is
not a persistent response cache; entries are evicted shortly after completion.

Optional model resilience controls:

```bash
OPENMED_SERVICE_RETRY_MAX_ATTEMPTS=3 \
OPENMED_SERVICE_RETRY_BACKOFF_INITIAL_SECONDS=0.05 \
OPENMED_SERVICE_CIRCUIT_BREAKER_FAILURE_THRESHOLD=3 \
OPENMED_SERVICE_CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS=30 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Model load and inference work is retried with bounded exponential backoff and
jitter, then counted against an in-process circuit breaker keyed by resolved
model/backend. While a breaker is open, model-backed endpoints return `503`
with error code `circuit_breaker_open` and a `Retry-After` header. See
[`Serving Resilience`](serving/resilience.md) for the full set of knobs.

Optional graceful-shutdown drain budget:

```bash
OPENMED_SERVICE_SHUTDOWN_DRAIN_SECONDS=30 \
OPENMED_SERVICE_SHUTDOWN_RELEASE_SECONDS=5 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Shutdown (SIGTERM or the end of the ASGI lifespan) runs one coordinated drain
in ordered phases, each bounded by the budget:

1. Readiness drops first (`/readyz` returns `503`), then admission closes on
   every surface. New model-backed REST and GraphQL requests, including
   `/jobs` submissions, get `503 not_ready` with a `Retry-After` header and
   `details.reason = "shutting_down"`. gRPC calls get `UNAVAILABLE` with
   details `shutting_down` and a `grpc-retry-pushback-ms` trailer when the
   server was built with `create_grpc_server` on the same runtime.
   `/livez` stays `200` throughout.
2. Accepted work may finish for up to `OPENMED_SERVICE_SHUTDOWN_DRAIN_SECONDS`
   (default `30`). Near the end of that window, NDJSON streams stop at their
   next event and end with one `{"type":"error","error":{"code":"shutting_down",...}}`
   line; buffered text that was not yet emitted is discarded, never flushed.
   gRPC streams end the same way with `UNAVAILABLE`. Async jobs stop at their
   next document boundary. A job still queued or running at the deadline is
   recorded as `cancelled` with `error.code = "shutting_down"` and
   `error.retryable = true`; a worker that finishes later cannot overwrite it.
   Terminal job callbacks sent during a drain make one bounded attempt.
3. Within `OPENMED_SERVICE_SHUTDOWN_RELEASE_SECONDS` (default `5`), batch queues
   are flushed, the gRPC server stops, the model warm pool is closed and its
   models are unloaded, and accelerator caches already in use are released.

Both values are finite, non-negative seconds. Set the pod termination grace
period above their sum. With `OPENMED_SERVICE_METRICS_ENABLED=true`,
`openmed_service_draining`, `openmed_service_drain_participant_total`, and
`openmed_service_drain_unfinished` report drain progress using only phase,
participant-category, and outcome labels.

Optional NDJSON stream bounds:

```bash
OPENMED_SERVICE_STREAM_WRITE_IDLE_SECONDS=30 \
OPENMED_SERVICE_STREAM_MAX_EVENTS=100000 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`OPENMED_SERVICE_STREAM_WRITE_IDLE_SECONDS` is how long one write to a
streaming client may stay blocked before the stream is stopped (default `30`).
`OPENMED_SERVICE_STREAM_MAX_EVENTS` is the most NDJSON lines one stream may
emit (default `100000`, maximum `10000000`). Both apply to
`/pii/extract/stream` and `/pii/deidentify/stream`, must be positive, and
cannot be disabled. See [NDJSON stream bounds](#ndjson-stream-bounds).

Bulk Data and SMART ingestion job bounds:

```bash
OPENMED_SERVICE_BULK_MAX_RUNNING_JOBS=4 \
OPENMED_SERVICE_BULK_MAX_RETAINED_JOBS=256 \
OPENMED_SERVICE_BULK_JOB_TTL_SECONDS=3600 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

The `/fhir/bulk/*` and `/fhir/smart-backend/ingestions` job managers each apply
these ceilings on their own. All three values are positive integers, and the
running ceiling must not exceed the retained cap; invalid values fail at
startup. A start beyond the running ceiling returns `503` with error code
`bulk_jobs_saturated` and a `Retry-After` header before any output directory
or task is created. Terminal job records expire after the TTL, and the oldest
terminal records are evicted first when the retained cap is reached. Running
jobs are never evicted. An expired job id returns the same `404` as an unknown
id. See [FHIR Bulk Data](interop/fhir-bulk-data.md#job-admission-and-retention)
for the per-request tuning limits.

Request-body time limits and connection bounds:

```bash
OPENMED_SERVICE_REQUEST_BODY_TIMEOUT_SECONDS=60 \
OPENMED_SERVICE_REQUEST_BODY_GRACE_SECONDS=10 \
OPENMED_SERVICE_REQUEST_BODY_MIN_BYTES_PER_SECOND=1024 \
OPENMED_SERVICE_LIMIT_CONCURRENCY=128 \
OPENMED_SERVICE_TIMEOUT_KEEP_ALIVE=5 \
OPENMED_SERVICE_TIMEOUT_GRACEFUL_SHUTDOWN=30 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

| Variable | Default | Bound |
| --- | --- | --- |
| `OPENMED_SERVICE_REQUEST_BODY_TIMEOUT_SECONDS` | `60` | Total time to receive one request body. |
| `OPENMED_SERVICE_REQUEST_BODY_GRACE_SECONDS` | `10` | Time allowed before the minimum rate applies. |
| `OPENMED_SERVICE_REQUEST_BODY_MIN_BYTES_PER_SECOND` | `1024` | Minimum average body rate; `0` keeps only the total deadline. |
| `OPENMED_SERVICE_LIMIT_CONCURRENCY` | `128` | Connections or tasks per worker process before Uvicorn answers `503`. |
| `OPENMED_SERVICE_TIMEOUT_KEEP_ALIVE` | `5` | Seconds an idle HTTP keep-alive connection stays open. |
| `OPENMED_SERVICE_TIMEOUT_GRACEFUL_SHUTDOWN` | `30` | Seconds shutdown waits for open connections before cancelling them. |

Every `POST`, `PUT`, and `PATCH` body is buffered before route parsing or
model execution, and it must arrive within these bounds. After the grace allowance, each received byte extends the
allowance by `1 / OPENMED_SERVICE_REQUEST_BODY_MIN_BYTES_PER_SECOND` seconds,
so a stalled body is rejected once the grace runs out and a trickling body is
rejected as soon as it falls behind the minimum rate. A steady upload is
limited only by the total deadline and the request-size limit. A rejected body
returns `408` with error code `request_body_timeout` and `Connection: close`.
Buffered chunks are released before that response is sent, and the response,
logs, and counters never contain body content or client addresses. The same
bounds apply to `/v1/workflows/*` bodies.

The reference launcher passes the connection bounds to Uvicorn. The matching
`--limit-concurrency`, `--timeout-keep-alive`, and `--timeout-graceful-shutdown`
flags override the environment. Each value must be a positive integer.
Uvicorn counts open connections, including idle keep-alive ones, and running
tasks. At the limit, it answers `503 Service Unavailable` in plain text without
calling the application. With the default 16 MiB request-size limit, the
default of 128 bounds buffered request bodies to about 2 GiB per worker.
`OPENMED_SERVICE_TIMEOUT_KEEP_ALIVE` is the HTTP idle-connection timeout,
separate from the model keep-alive `OPENMED_SERVICE_KEEP_ALIVE`. If a load
balancer reuses upstream connections, keep its idle timeout below this value.
Keep `OPENMED_SERVICE_TIMEOUT_GRACEFUL_SHUTDOWN` below the orchestrator's stop
grace period (45 seconds in the Helm chart and the Compose bundle). The
application drain that follows waits only for work that outlived its request,
for up to `OPENMED_SERVICE_SHUTDOWN_DRAIN_SECONDS`.

Uvicorn does not time out a connection that never finishes sending its request
headers. Bound header read time and per-client connections at the reverse
proxy or ingress in front of a network-exposed service. Custom ASGI launchers
must set equivalent limits themselves.

With metrics enabled, `/metrics` also exposes
`openmed_service_request_body_timeout_total`, labelled only by `reason`
(`deadline` or `min_rate`), and the unlabelled
`openmed_service_connection_rejected_total`. Uvicorn rejects connections before
the application runs, so the reference launcher counts its fixed
connection-limit warning with
`openmed.service.request_limits.ConnectionLimitLogFilter` on the
`uvicorn.error` logger. Both counters are per worker process.

Optional pull-only Prometheus metrics endpoint:

```bash
OPENMED_SERVICE_METRICS_ENABLED=true python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`GET /metrics` is disabled by default and returns `404` unless
`OPENMED_SERVICE_METRICS_ENABLED` is set to a truthy value such as `true` or
`1` before the app starts. When enabled, the endpoint renders Prometheus 0.0.4
text exposition for aggregate request counts, request duration histograms,
in-flight request count, warm-pool model load/eviction counters, and aggregate
circuit-breaker state gauges. Metrics
are pull-only: OpenMed does not push them to any remote service. Scrape it from
a locally scoped Prometheus or sidecar, and avoid exposing it directly to
untrusted networks. Metric labels are limited to static route templates and
HTTP status codes; text, model outputs, entities, client identity, document
content, and PHI are never used as label values.

Timeouts end the client wait, not the underlying threadpool work. REST inference
calls using request timeouts, GraphQL resolver calls, and batch submissions
retain any concurrency permits and their shutdown-drain tokens until work
finishes or fails. Drain-token and orphaned-work accounting also apply when
neither a concurrency limit nor a rate limit is configured.
While that work occupies a configured concurrency bound, new work returns `503
service_busy`. Parallel GraphQL resolvers require separate model slots under
the same bound. The existing REST `504 timeout` response is unchanged.
`openmed_service_orphaned_work` counts admitted requests with outstanding work
after their HTTP wait ends, without labels or input values; it returns to zero
when that work settles. Timing out does not forcibly terminate model threads.

Optional MLX-LM paged KV-cache budget for long-note generation:

```bash
OPENMED_SERVICE_MLX_PAGED_KV_CACHE_BUDGET=512MiB \
OPENMED_SERVICE_MLX_PAGED_KV_CACHE_PAGE_TOKENS=128 \
OPENMED_SERVICE_MLX_PAGED_KV_CACHE_CHUNK_TOKENS=512 \
OPENMED_SERVICE_MLX_PAGED_KV_CACHE_BYTES_PER_TOKEN=65536 \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

`OPENMED_SERVICE_MLX_PAGED_KV_CACHE_BUDGET` is disabled when unset. It accepts
raw bytes or size suffixes such as `MiB` and `GiB`. The exact dense-equivalent
context is
`floor(budget / (page_tokens * bytes_per_token)) * page_tokens`. If
`OPENMED_SERVICE_MLX_PAGED_KV_CACHE_WINDOW_TOKENS` is lower than that capacity,
the lower window is used. Longer prompts remain bounded to the configured
resident window and surface aggregate occupancy/eviction counters through
`/metrics`:

- `openmed_service_mlx_paged_kv_cache_occupancy_pages`
- `openmed_service_mlx_paged_kv_cache_capacity_pages`
- `openmed_service_mlx_paged_kv_cache_peak_pages`
- `openmed_service_mlx_paged_kv_cache_eviction_total`
- `openmed_service_mlx_paged_kv_cache_budget_bytes`

Optional OpenTelemetry tracing:

```bash
OPENMED_SERVICE_OTLP_ENDPOINT=http://otel-collector:4318/v1/traces \
python -m openmed.service.logging --host 127.0.0.1 --port 8080
```

Tracing is disabled by default and the OTLP exporter is created only when
`OPENMED_SERVICE_TRACING_ENABLED=true` or `OPENMED_SERVICE_OTLP_ENDPOINT` is
set. Request spans honor incoming W3C `traceparent` headers and include only
no-PHI attributes such as route templates, status codes, request IDs, stage
names, counts, labels, lengths, and durations. See
[REST Tracing](./serving/tracing.md) for the full configuration contract.

## Reliability Changes

- Requests now run against one shared service runtime per process, including a shared `OpenMedConfig` and bounded warm-pool loader.
- Blocking inference is executed off the event loop and guarded by the active profile timeout (`prod=300s`, `test=60s`, etc.).
- Streaming de-identification advances the blocking core iterator in the
  threadpool and applies the same active-profile timeout to the complete stream.
- Streaming PII extraction applies one active-profile deadline across every
  extraction window, and both NDJSON streams bound slow consumers and event
  counts; see [NDJSON stream bounds](#ndjson-stream-bounds).
- Text-bearing inference requests are capped before model execution to bound memory use.
- Loaded model pipelines can be released manually with `POST /models/unload`.
- `/privacy-gateway/complete` redacts PHI before the configured external LLM
  egress and re-identifies only after validating returned placeholders.
- `OPENMED_SERVICE_MAX_RESIDENT_MODELS` evicts the least-recently-used idle model when mixed-model traffic exceeds the configured resident limit.
- Inference requests accept `keep_alive` to schedule model unloading after the model becomes idle.
- Dynamic request batching can be enabled for compatible `/analyze` and `/pii/extract` traffic with `OPENMED_SERVICE_BATCHING_ENABLED=true`.
- CORS remains disabled unless exact origins are listed, and Host headers are
  checked against the configured trusted-host allowlist.
- Identical in-flight inference requests can be coalesced with `OPENMED_SERVICE_COALESCING_ENABLED=true`.
- Model load and inference work uses bounded retry and an in-process circuit
  breaker. Open breakers fail fast with `503` and `Retry-After`.
- `/livez` reports process liveness, `/readyz` reports startup readiness, and `/health` remains the backward-compatible health alias.
- Graceful shutdown drops readiness, refuses new work on REST, GraphQL and gRPC with a retryable `shutting_down` result, lets accepted requests, streams and jobs finish or end with a typed terminal result within `OPENMED_SERVICE_SHUTDOWN_DRAIN_SECONDS`, then releases batchers, models and accelerators within `OPENMED_SERVICE_SHUTDOWN_RELEASE_SECONDS`.
- Bulk Data and SMART ingestion jobs have running, retained and TTL ceilings; saturated starts fail fast with `503` `bulk_jobs_saturated` and `Retry-After`.
- `/metrics` is opt-in, pull-only, and exposes aggregate counts, gauges, and latency histograms without PHI-derived labels.
- OpenTelemetry tracing is opt-in, honors incoming trace context, and exports only no-PHI span attributes when configured.
- Application endpoint errors and invalid Host headers use one JSON envelope
  across validation, bad-request, timeout, and internal errors. A CORS
  preflight rejected by Starlette's middleware can instead use its native
  plain-text response.
- `/pii/deidentify` still accepts the legacy `shift_dates` boolean, but it is now a deprecated alias for `method="shift_dates"`.

## Endpoints

### Governed workflows

Five versioned `POST` routes inspect service-custodied actions and record
review or cancellation metadata. Opaque references stay in JSON bodies rather
than URLs. None of these routes dispatches, replays or compensates an effect.

| Route | Required scope | Behavior |
| --- | --- | --- |
| `/v1/workflows/preflight` | `workflow:read` | Read permission and policy findings |
| `/v1/workflows/preview` | `workflow:read` | Inspect the content-free effect plan |
| `/v1/workflows/status` | `workflow:read` | Read lifecycle and effect evidence |
| `/v1/workflows/review-receipts` | `workflow:review` | Submit a previously consumed approval receipt |
| `/v1/workflows/cancel` | `workflow:cancel` | Record cancellation intent |

The routes are disabled by default. A host application must configure
[existing authentication](serving/authentication.md), inject a synchronous local
`WorkflowGovernanceService`, and opt in with `WorkflowHTTPPolicy`. Passing a
service alone does not enable the routes. Review submissions and cancellation
have separate opt-ins. Every route requires an authenticated principal and its
fixed scope, even if global route exemptions or scope overrides are configured.
Disabling global authentication cannot make a workflow route public.

```python
from openmed.service.app import create_app
from openmed.service.governed_workflows import WorkflowHTTPPolicy

# custody_service is your trusted local governance implementation.
app = create_app(
    workflow_service=custody_service,
    workflow_policy=WorkflowHTTPPolicy(
        enabled=True,
        allow_review_submissions=True,
        allow_cancellation=True,
        timeout_seconds=5.0,
    ),
)
```

All requests require exactly these six reference fields. The identifiers below
are synthetic. Inspection may set `expected_state_digest` and `request_id` to
`null`; mutations require both a state digest and a fresh random request ID.

```json
{
  "schema_version": "openmed.service.workflow_request.v1",
  "run_id": "run_11111111111111111111111111111111",
  "workflow_id": "workflow:test.example/review@1.0.0",
  "action_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "expected_state_digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "request_id": "req_22222222222222222222222222222222"
}
```

Receipt submission additionally requires `receipt`, serialized with the existing
`ApprovalReceipt.to_dict()` contract. The service must verify it against its
trusted custody and recheck reviewer authority, run/caller isolation,
purpose/projection policy, exact action/state binding, expiry and durable
idempotency atomically at commit. The v2 receipt contains only action/token digests, an `approved` code and its
schema version; reviewer roles and timestamps remain private service custody.
A caller-supplied digest or well-formed receipt is insufficient authority. The adapter does not issue or
consume approval tokens. It binds the receipt and supplies fresh trusted clocks for verification and
submission; the service owns expiry checks and the final atomic authority check.

The response uses `openmed.service.workflow_response.v1`, the existing
`ActionPhase`, `WorkflowOutcome` and `EffectRecord` wire vocabularies, opaque
identifiers, digests and effect counts. It contains no clinical payload,
credential or protected preview text. `cancellation_requested: true` acknowledges
recorded intent; it does not claim an in-flight operation has stopped or undo a
committed effect. Production effect execution belongs to the host's separately
enabled, permission-gated dispatcher.

The trusted service owns compare-and-set state and durable duplicate handling.
Identical repeated mutations must return the original acknowledgement; reuse of
a request ID for different content must fail. The HTTP adapter has no mutation
cache or automatic retry. A timeout or unexpected service exception during a
mutation returns `workflow_mutation_unknown` because its worker may continue.
Inspect status through the custody service before deciding whether to repeat
the exact request with the same ID. Do not interpret a transport failure as proof
that a mutation was rolled back.

Requests require `application/json`, no query parameters, a body at most 64 KiB,
at most 256 parsed nodes and depth eight. Duplicate keys, nonfinite numbers,
unknown fields and unsupported versions are refused. Responses contain at most
128 effect records and 256 KiB of serialized metadata. A service call deadline
must be greater than zero and at most 30 seconds. Request bodies, receipts and
responses never become access-log fields; arbitrary `X-Request-ID` values are
replaced with random UUIDs before shared logging. Use opaque request IDs only.
Successful workflow responses and adapter errors carry `Cache-Control: no-store`.

The OpenAPI export derives exact fields, identifier grammars and enum/reason
vocabularies from governance types. Native Python checks also enforce cross-field
bindings, effect ordering, counts and custody, which JSON Schema cannot prove.
Workflow errors use the existing `error` envelope with fixed messages and codes:

| Status | Workflow codes |
| --- | --- |
| 401 | `workflow_authentication_required` |
| 403 | `workflow_forbidden`, `workflow_receipt_unverified` |
| 409 | `workflow_conflict`, `workflow_receipt_expired`, `workflow_receipt_future`, `workflow_terminal` |
| 413 | `workflow_request_too_large` |
| 422 | `workflow_invalid_input` |
| 502 | `workflow_invalid_result` |
| 503 | `workflow_disabled`, `workflow_unavailable`, `workflow_service_failed`, `workflow_mutation_unknown` |

Existing authentication middleware may return its own controlled authentication
codes before the adapter runs. These offline adapter tests use synthetic custody
and establish HTTP behavior, not clinical validation or a production database's
durability guarantee.


#### Typed workflow clients

Python and TypeScript clients strictly parse the declared metadata responses,
recompute preview and run-bound effect commitments, and preserve schema version,
action digest, phase, outcome, receipt digest and cancellation intent. Unknown
versions, extra fields, duplicate JSON keys, malformed successful responses and
binding mismatches fail with fixed `WorkflowClientError` diagnostics. Errors
retain controlled code/status and a validated opaque correlation ID; they do
not retain server messages, details, response bodies or transport exceptions.
A parsed snapshot is evidence to inspect, not clinical execution authority.

```python
import threading
from openmed.agent.correlation import RunId
from openmed.agent.identifiers import WorkflowId
from openmed.service.client import (
    OpenMedClient, WorkflowClientError, WorkflowPollPolicy, WorkflowReference,
)

reference = WorkflowReference(
    RunId.parse("run_" + "1" * 32),
    WorkflowId.parse("workflow:test.example/review@1.0.0"),
    "sha256:" + "2" * 64,
)
stop = threading.Event()
with OpenMedClient("http://127.0.0.1:8080") as client:
    try:
        view = client.poll_workflow(
            reference,
            policy=WorkflowPollPolicy(max_requests=20, timeout_seconds=60),
            stop_event=stop,
        )
        print(view.phase.value, view.to_dict()["committed_effect_count"])
    except WorkflowClientError as error:
        print(error.code)
```

`workflow_preflight`, `workflow_preview` and `workflow_status` make one request
by default. Explicit `WorkflowReadOptions(max_attempts=3)` permits up to three
inspection attempts only for transport or declared temporary service failures.
`poll_workflow` makes at most 100 status requests within a five-minute deadline;
it returns on `waiting-review`, `completed` or `aborted`, without accepting a
receipt or requesting cancellation. A timeout/cancellation error preserves the
last strictly validated view when one exists. Per-request timeouts are at most
30 seconds. Python `stop_event` is cooperative between requests, response chunks
and interruptible waits; a synchronous HTTP read already in flight can run until
its bounded HTTPX I/O timeout. The deadline is rechecked after each chunk and
request. Custom synchronous transports must enforce their own I/O timeout.

State changes require separate `workflow_submit_receipt(reference, receipt)` or
`workflow_cancel(reference)` calls with both a fresh expected-state digest and
random `req_` idempotency ID. They make one attempt. `mutation_outcome` is
`not_attempted` before dispatch, `refused` for declared refusals, and `unknown`
for transport, timeout, malformed success or ambiguous service failures.
Inspect status before deciding on another explicit call after an unknown result.
A locally cancelled HTTP request cannot revoke a receipt already recorded.
Server cancellation records intent and does not undo committed effects.

TypeScript provides the equivalent `WorkflowSnapshot`, `WorkflowReadOptions`,
`WorkflowMutationOptions`, `WorkflowPollOptions` and `WorkflowClientError`, using
`AbortSignal` and millisecond bounds. `workflowReviewReceipts` preserves exact v2 receipt metadata and rejects role or
timestamp fields; the client cannot infer authority from serialized metadata.

A successful receipt response must acknowledge the submitted receipt digest.
A successful cancellation response must report a cancellation request or an aborted phase.
Transport exceptions cannot declare a mutation refused; only a validated server
refusal can. Otherwise the mutation result stays unknown, and inspection must
reconcile it before further action. Diagnostic metadata uses only closed codes,
bounded status and correlation identifiers, and a validated last snapshot.
See the [TypeScript client](https://github.com/maziyarpanahi/openmed/blob/master/clients/typescript/README.md)
for runnable usage and the shared offline wire tests. Responses are bounded by
256 KiB, depth eight, 4,096 values and 128 effects; requests by 64 KiB. No client
validates human custody, issues approval, executes effects or follows redirects.


### `POST /v1/systemone`

The [opt-in System One privacy route](api/fixed-option-decisions.md#de-identifying-system-one-requests) masks state and question text before scoring. The caller needs both `pii:write` and `decisions:write`. Configure authentication, positive rate limits and local-only inference before enabling it.

### `POST /v1/decisions`

Evaluates a bounded caller-supplied choice, ordering, multi-label, boolean, or
scalar request and returns calibrated confidence, backend identity, typed
abstention and failure states, and mandatory review metadata. The default
backend is local and deterministic; operators can inject a permissively
licensed encoder, cross-encoder, or small specialist backend. The route also
accepts the text-only OpenAI-compatible Decisions body and answers in that
shape; see [one route, two request shapes](./api/fixed-option-decisions.md#one-route-two-request-shapes).
Every response in either shape carries a value-free `receipt`, signed with the
receipt signing key when one is configured; see
[policy receipts](./api/fixed-option-decisions.md#policy-receipts).
See the [fixed-option decision API](./api/fixed-option-decisions.md) for the
canonical schemas, limits, and client examples.

### `GET /health`

Health response outside the `dev` profile:

```json
{
  "status": "ok",
  "service": "openmed-rest"
}
```

`GET /health` remains the backward-compatible health alias and never requires
authentication. Only the `dev` profile adds `version` and `profile` to it.
Other clients read them from `GET /service/metadata`.

### `GET /service/metadata`

Authenticated operator metadata. It is not part of the published OpenAPI
contract. When authentication is enabled, any authenticated principal can read
it and anonymous callers get `401`:

```json
{
  "service": "openmed-rest",
  "version": "<installed OpenMed version>",
  "profile": "prod"
}
```

### `GET /livez`

Liveness response:

```json
{
  "status": "ok",
  "service": "openmed-rest"
}
```

### `GET /readyz`

Readiness response after startup preload completes:

```json
{
  "status": "ready",
  "service": "openmed-rest"
}
```

Before startup readiness, `/readyz` returns `503` with `error.code` set to
`not_ready`. With `OPENMED_SERVICE_REPLICA_MODE=multi`, it returns `503` with
`error.code` set to `replica_unsafe_state` while an enabled replica-local
component is neither disabled nor accepted; `error.details.components` lists
the categories. See
[Replica-local state](deploy/autoscaling.md#replica-local-state-and-safe-topologies).
When persisted shared state is outside this build's compatibility window,
`/readyz` returns `503` with `error.code` set to `incompatible_state` and
value-free per-component reasons; see
[Zero-Downtime Upgrades](deploy/upgrades.md).

### `GET /models/loaded`

Returns currently cached model resources and idle-unload status:

```json
{
  "default_keep_alive_seconds": 600.0,
  "max_resident_models": 2,
  "warm_models": ["disease_detection_superclinical"],
  "models": {
    "OpenMed/OpenMed-NER-DiseaseDetect-SuperClinical-434M": {
      "models": 0,
      "tokenizers": 0,
      "pipelines": 1,
      "active_requests": 0,
      "keep_alive_seconds_remaining": 287.4,
      "resident": true
    }
  }
}
```

### `GET /v1/capabilities`

Returns the value-free [capability descriptor](api/capabilities.md) of this
server: installed backends and surfaces, the served public model ids, the
canonical schema versions, the policy profile names and a `sha256:` digest of
the descriptor. It never contains hostnames, filesystem paths, cache locations
or environment values. With authentication enabled it requires `models:read`,
like `GET /models/loaded`.

### `POST /models/unload`

Unload one inactive model:

```json
{
  "model_name": "disease_detection_superclinical"
}
```

Unload all inactive models:

```json
{
  "all": true
}
```

If a model has active requests, the service leaves it loaded and reports the active request count.

### `POST /analyze`

Request body:

```json
{
  "text": "Patient started imatinib for CML.",
  "model_name": "disease_detection_superclinical",
  "confidence_threshold": 0.0,
  "group_entities": false,
  "aggregation_strategy": "simple",
  "keep_alive": "5m"
}
```

Returns the same shape as OpenMed `analyze_text(..., output_format="dict")`.

### `POST /brief`

Build a local guarded brief with `text`, `model` (local alias), `profile` and an
optional opaque `review_id`. Configure the trusted application review provider
as described in [Clinical brief](clinical/clinical-brief.md). Missing review or
local model configuration fails closed. The response contains protected summary
text plus value-free citations, metrics and review metadata; never log it.

### `POST /ground`

Ground synthetic text or pre-extracted entity objects against caller-provisioned
local terminology snapshots:

```json
{
  "text": "Aspirin 81 mg daily",
  "systems": ["rxnorm"],
  "lang": "en",
  "top_k": 5,
  "offline": true
}
```

For example:

```bash
curl --fail-with-body --max-time 30 \
  -X POST "http://127.0.0.1:8080/ground" \
  -H "Content-Type: application/json" \
  -d '{"text":"Aspirin 81 mg daily","systems":["rxnorm"],"lang":"en","top_k":5,"offline":true}'
```

`source_language` remains accepted as a compatibility alias for `lang`.
Unsupported terminology systems return the standard `422` validation envelope.
The route is covered by the service request-body and throttle middleware, so an
oversized body returns `413` and a rate-limited request returns `429`.

The route is offline by default. Restricted terminologies such as UMLS and
SNOMED CT require an explicitly configured, user-licensed terminology source;
OpenMed never bundles those vocabularies.

### `POST /pii/extract`

Request body:

```json
{
  "text": "Paciente: Maria Garcia, DNI: 12345678Z",
  "lang": "es",
  "use_smart_merging": true,
  "keep_alive": "10m"
}
```

Returns the same shape as `extract_pii(...).to_dict()`.

### `POST /pii/extract/stream`

Streams incremental span events for long inputs. It accepts every
`/pii/extract` field plus `chunk_size` (`1` to `32768`, default `1024`),
`window_chars` (default `4096`), `tokenizer_context_chars` (default `128`),
`max_entity_chars` (default `512`), and `include_text` (default `true`; set it
to `false` to omit span surfaces from events). The response media type is
`application/x-ndjson`; each line is one event with `type` `emit`, `retract`,
or `final`, plus a PHI-free `audit` object.

One deadline, the active-profile `timeout`, spans every extraction window. It
is checked before each window starts and bounds each window's wait, so the
stream ends on time even if a model window is slow; the last line is then the
standard `timeout` error:

```json
{"type":"error","error":{"code":"timeout","message":"Request exceeded configured timeout of 60 seconds","details":{"timeout_seconds":60.0}}}
```

Model failures end the stream with a value-free `bad_request` or
`internal_error` line instead. A worker thread cannot be interrupted, so when
the stream stops while a window is still running, the model reference and the
admission slot stay held (and are counted as orphaned work) until that window
returns; they are never reused while the model is busy.

### `POST /pii/deidentify`

Request body:

```json
{
  "text": "Paciente: Maria Garcia, DNI: 12345678Z",
  "method": "mask",
  "lang": "es",
  "keep_mapping": true,
  "keep_alive": "10m"
}
```

Date shifting:

```json
{
  "text": "Paciente: Maria Garcia, fecha: 15/01/2020",
  "method": "shift_dates",
  "date_shift_days": 30,
  "lang": "es"
}
```

OpenMed 5.0 removed the `shift_dates: true` boolean alias. A request that still sends `shift_dates` gets `422 validation_error`; see [the 5.0 migration guide](migration/4.3-to-5.0.md#date-shift-boolean-alias).

Returns `deidentify(...).to_dict()`. When `keep_mapping=true` and mapping data exists, a `mapping` field is included.

Every success body also has a `receipt` member: a value-free
[policy receipt](api/policy-receipts.md#rest-responses) with the policy,
method, model, detectors and span counts by canonical label, never text. It is
signed when the service has a receipt signing key
(`OPENMED_SERVICE_RECEIPT_SIGNING_SECRET`, its `_FILE` form or
`OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE`) and unsigned otherwise. A
configured key that cannot be read fails the request with `internal_error`
before the model runs. The 4.3 opt-in (`Prefer: return=receipt` or
`include_receipt=true`) is accepted and changes nothing.

### `POST /pii/deidentify/stream`

Use the streaming endpoint when a client should receive safe redacted output
before a long de-identification request finishes. It accepts every
`/pii/deidentify` request field plus an optional `chunk_size` from `1` to
`32768` characters (default `1024`):

```json
{
  "text": "Patient Maria Garcia called 555-0100 before discharge.",
  "method": "mask",
  "lang": "en",
  "chunk_size": 16
}
```

The response media type is `application/x-ndjson`. Each line is one complete
JSON object. Redacted output records arrive in order:

```json
{"type":"chunk","index":0,"redacted_text":"Patient [NAME] called "}
{"type":"chunk","index":1,"redacted_text":"[PHONE] before discharge."}
{"type":"final","audit":{"span_count":2,"spans":[{"start":8,"end":20,"canonical_label":"PERSON","text_hash":"hmac-sha256:..."}],"stream":{"chunks":4,"max_buffer":4096,"max_observed_buffer":55}},"spans":[{"start":8,"end":20,"canonical_label":"PERSON","text_hash":"hmac-sha256:..."}]}
{"type":"receipt","receipt":{"receipt_type":"deidentification","decision":"completed","source_schema":"openmed.deidentification_stream.v1","counts":{"chunks":2,"documents":1,"entities":2,"entities.PERSON":1,"entities.PHONE":1},"labels":{"method":"mask","language":"en"},"signature":null,"...":"..."}}
```

Concatenate `redacted_text` from records whose `type` is `chunk` to reconstruct
the complete redacted document. The core carry-over buffer holds unsafe tails,
so an identifier split across input chunks is not emitted partially. The final
record contains global-offset spans and the aggregate audit record; these carry
offsets, labels, and HMAC hashes rather than source surfaces.
When `keep_mapping=true` (or the selected policy requires reversible mapping),
the final record also contains the same opt-in `mapping` shape as the
single-shot endpoint. Treat that mapping as PHI and do not log or persist it
without the same controls used for the source document. Mapping-enabled streams
use one full-document core window so placeholder numbering remains identical to
the single-shot result; omit `keep_mapping` when early incremental output is the
priority.

The stream ends with exactly one `receipt` record, after the `final` record
or after an in-band `timeout`, `bad_request` or `internal_error` record. Its
counts cover the completed document only: after an error record the receipt
has `decision: "failed"`, the error code as its only reason code,
`documents: 0`, no span counts and no `output_text` digest. A signed receipt's
`output_text` digest covers the concatenated `redacted_text` of the chunk
records. Read records until the connection closes rather than stopping at
`final`.

Python clients can consume the response without buffering the NDJSON body:

```python
import json

import requests

with requests.post(
    "http://127.0.0.1:8080/pii/deidentify/stream",
    json={"text": "Patient Maria Garcia called 555-0100.", "chunk_size": 16},
    stream=True,
    timeout=310,
) as response:
    response.raise_for_status()
    for line in response.iter_lines():
        if line:
            event = json.loads(line)
            if event["type"] == "chunk":
                consume_redacted_text(event["redacted_text"])
```

If the configured service timeout is reached after the response has started,
the stream emits one line with `type: "error"` and the standard `timeout`
error fields, then the closing `receipt` line; no `chunk` or `final` line
follows the error. A client disconnect stops iteration without emitting
further lines, including the receipt.
In both cases the timeout or cancellation is recorded as the model request
outcome, and the model reference is released so the `keep_alive` idle-unload
timer and warm-pool eviction apply. A core window that is still running in a
worker thread when the stream ends cannot be interrupted, so the service keeps
the model reference until that window returns, discards its output, and then
releases the reference. Streamed source text is never written to service logs.

### NDJSON stream bounds

`/pii/extract/stream` and `/pii/deidentify/stream` share these bounds. Each
one ends the stream with at most one `type: "error"` line carrying a
controlled code and no request content, and the stream has no `final` line.
After a request-deadline `timeout` line the de-identification stream still
sends its closing `receipt` line; after an event-cap or write-idle line, or a
graceful-shutdown `shutting_down` line, no event follows, not even the
receipt. The receipt line counts toward the event cap.

| Bound | Setting | Terminal `error.code` | `error.details` |
| --- | --- | --- | --- |
| Request deadline | active-profile `timeout` | `timeout` | `timeout_seconds` |
| Event cap | `OPENMED_SERVICE_STREAM_MAX_EVENTS` | `stream_event_limit` | `max_events` |
| Write idle | `OPENMED_SERVICE_STREAM_WRITE_IDLE_SECONDS` | `stream_write_idle` | `write_idle_seconds` |

The write-idle bound applies when one write to the client stays blocked, for
example because the client stopped reading. The blocked write is abandoned,
the `stream_write_idle` line is offered to the client for up to one second,
and the stream stops producing events. If the client still is not reading,
the response is left incomplete (no chunked terminator) and the server closes
the connection. The service logs only the code.

A stream holds its model reference, its concurrency permit
(`OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY`), and its graceful-shutdown
drain slot until its body ends, not only until response headers are sent.

### `POST /privacy-gateway/complete`

Request body:

```json
{
  "text": "Patient Maria Garcia called 555-0100.",
  "confidence_threshold": 0.9,
  "detector_confidence_floor": 0.0,
  "policy": "strict",
  "disallowed_entity_categories": [],
  "lang": "en",
  "keep_alive": "10m"
}
```

The service detects PHI locally, replaces spans with `OPENMED_PHI` placeholder
tokens, runs an independent outbound tripwire scan, sends only the redacted
prompt to the operator-configured transport, and substitutes known placeholders
back into the external response. Unknown or mangled placeholders fail closed.

Successful response shape:

```json
{
  "request_id": "4e22b0c3-4b56-4d2f-9c0d-9f2c9d331c21",
  "redacted_prompt": "Patient <<OPENMED_PHI_NAME_...>> called <<OPENMED_PHI_PHONE_...>>.",
  "external_response": "Echo Patient <<OPENMED_PHI_NAME_...>> called <<OPENMED_PHI_PHONE_...>>.",
  "reidentified_text": "Echo Patient Maria Garcia called 555-0100.",
  "entity_counts": {
    "NAME": 1,
    "PHONE": 1
  },
  "placeholder_hashes": ["..."],
  "receipt": {
    "receipt_type": "privacy_gateway.completion",
    "decision": "forwarded",
    "source_schema": "openmed.service.privacy_gateway.v1",
    "policy": {"policy_id": "strict", "version": null, "digest": "sha256:..."},
    "reason_codes": [],
    "counts": {
      "entities": 2,
      "entities.NAME": 1,
      "entities.PHONE": 1,
      "placeholders": 2,
      "response_placeholders": 2,
      "tripwire_residual_entities": 0
    },
    "count_bands": {},
    "digests": {
      "audit_record": "sha256:...",
      "detector": "sha256:...",
      "external_response": "hmac-sha256:...",
      "placeholders": "sha256:...",
      "redacted_prompt": "hmac-sha256:...",
      "route.decision_event": "sha256:...",
      "route.table": "sha256:...",
      "transport_endpoint": "sha256:..."
    },
    "labels": {
      "route.egress_class": "public_internet",
      "route.provider_id": "legacy-privacy-gateway",
      "route.reason_code": "route_matched",
      "route.route_id": "legacy-privacy-gateway",
      "transport": "http"
    },
    "flags": {
      "placeholders_validated": true,
      "route.shadow": false,
      "tripwire_clear": true
    },
    "evidence": [],
    "issued_at": "2026-12-23T00:00:00Z",
    "signature": {"algorithm": "HMAC-SHA256", "key_id": "...", "value": "..."},
    "schema_version": 1
  }
}
```

`receipt` is a value-free [policy receipt](api/policy-receipts.md#policyreceipt)
of the forwarded request. It records the policy name and a digest of its
thresholds and disallowed categories, the redacted entity counts, the
placeholders sent and returned, the tripwire result, and digests of the
detector model name, the transport endpoint and the matching audit-trail
record. With a receipt signing key (`OPENMED_SERVICE_RECEIPT_SIGNING_SECRET`
or a keyring file) it also holds keyed digests of the redacted prompt and the
model response and an HMAC-SHA256 signature, so it can be verified offline with
`verify_policy_receipt(receipt, key)`. It never holds the prompt, the response,
placeholder tokens or the values they replace. The service resolves the
signing key before any egress, so an unusable keyring fails the request closed.

The `route.*` keys are the route section: the provider id, egress class,
reason code and route id the model router chose, the fallback reason and the
passed-over provider when a fallback served the request, the route-table
digest, the entry hash of the request's `model_route.decision` event and the
shadow flag. The keys are the same as in the
[privacy proxy receipt](service/privacy-proxy.md#policy-receipts), and
`openmed.service.model_router.receipt_route_section(receipt)` reads them back.

A request that policy or the outbound tripwire blocks answers with an error
and no receipt, and nothing is forwarded. The block is still appended to the
in-process audit trail.

Every request outcome is appended as one value-free `privacy_gateway.forwarded`,
`privacy_gateway.blocked`, `privacy_gateway.rejected` or
`privacy_gateway.transport_error` event to the core
[tamper-evident audit chain](security/tamper-evident-audit-log.md) held by
`app.state.privacy_gateway_audit_trail`. The receipt's `digests.audit_record`
is the entry hash of the request's event, so it can be checked with
`openmed audit verify-chain` after the chain is written with
`trail.chain.write(path)`. The event records
counts, policy thresholds and categories, `sha256:` placeholder and endpoint
digests, codes and the transport type; a request id or policy name that is not
a whitespace-free label is recorded by digest only.

### `POST /omop/load`

Loads newline-delimited grounded note records into an in-memory OMOP CDM v5.4
build over the existing `openmed.interop.omop` loader and returns a PHI-free
summary. `records_jsonl` carries the grounded results as a JSONL string;
`validate_constraints` optionally reports CDM constraint violations. The request
body carries clinical text and must be treated as PHI, but the response contains
only counts, hashed note identifiers, and span offsets.

Request body:

```json
{
  "records_jsonl": "{\"document_id\": \"note-1\", \"person_id\": \"patient-1\", \"note_text\": \"Patient reports diabetes.\", \"entities\": [{\"text\": \"diabetes\", \"domain_id\": \"Condition\", \"start\": 16, \"end\": 24, \"concept_id\": 201820, \"vocabulary_id\": \"SNOMED\"}]}\n",
  "vocabulary_version": "SNOMED-2026",
  "validate_constraints": true
}
```

Successful response shape:

```json
{
  "row_counts": {
    "note": 1,
    "note_nlp": 1,
    "condition_occurrence": 1
  },
  "rejection_counts": {},
  "rejected_spans": [],
  "source_note_hashes": ["..."],
  "constraint_violations": {
    "count": 0,
    "by_reason": {}
  }
}
```

## Error Envelope

Application endpoint errors and invalid Host headers use this shape:

A CORS preflight is handled before the endpoint. If Starlette rejects its
origin, method, or requested headers, the response can be plain text rather
than this JSON envelope. Clients should check the status and content type before
decoding an error body.

```json
{
  "error": {
    "code": "<stable machine-readable error code>",
    "message": "human-readable summary",
    "details": null
  }
}
```

Validation example:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Request validation failed",
    "details": [
      {
        "field": "body.text",
        "message": "Text must not be blank",
        "type": "value_error"
      }
    ]
  }
}
```

Failures raised by the public Python taxonomy keep their stable class code in
this envelope. Input, configuration, and policy errors use HTTP 400;
capability and budget errors use HTTP 503; and internal or inference errors use
HTTP 500 with `details` set to `null`. See
[Structured public errors](api/errors.md) for the complete mapping and
compatibility guarantees. Request-schema failures continue to use HTTP 422 and
`validation_error` as shown above.

JSON structure limits run before route parsing. For `POST`, `PUT`, and
`PATCH` bodies sent as `application/json`, `application/*+json`, or with no
`Content-Type`, the shared request-limit middleware streams the body through a
structural pre-scan using the `OperationalLimits` defaults: nesting depth 32,
100,000 JSON values, and 4 MiB for the longest decoded string or object key.
Escapes such as `\u00e9` are measured after decoding, and UTF-16 or UTF-32
bodies are scanned after transcoding. The first violation returns HTTP 413
before the framework parser, Pydantic validation, or the route handler runs:

```json
{
  "error": {
    "code": "json_structure_exceeded",
    "message": "Request rejected by an operational limit",
    "details": {"category": "nodes", "ceiling": 100000}
  }
}
```

`category` is `depth`, `nodes`, or `string_bytes`, and `ceiling` is the
configured maximum. The response and logs never include request values.
Malformed JSON is left to the route's normal `422` handling, and other media
types are not scanned. `JSON_STRUCTURE_ROUTE_OVERRIDES` in
`openmed.service.request_limits` documents per-route ceilings for legitimate
larger arrays; `/cohort/resolve` allows 250,000 values for caller-supplied
concept hierarchies. `/graphql` request envelopes, including `variables`,
receive the same default JSON ceilings; GraphQL document complexity remains a
separate GraphQL-layer limit.

Timeout example:

```json
{
  "error": {
    "code": "timeout",
    "message": "Request exceeded configured timeout of 300 seconds",
    "details": {
      "timeout_seconds": 300
    }
  }
}
```

## Docker

Build:

```bash
docker build -t openmed:local .
```

Run:

```bash
docker run --rm -p 127.0.0.1:8080:8080 \
  -e OPENMED_PROFILE=prod \
  -e OPENMED_SERVICE_KEEP_ALIVE=10m \
  -e OPENMED_SERVICE_PRELOAD_MODELS=disease_detection_superclinical \
  -e OPENMED_SERVICE_MAX_RESIDENT_MODELS=2 \
  -e OPENMED_SERVICE_CORS_ORIGINS=http://localhost:5173 \
  -e OPENMED_SERVICE_TRUSTED_HOSTS=127.0.0.1,localhost \
  openmed:local
```

### Docker Compose

Use the provided `docker-compose.yml` to build and start the service with a
single command. The Compose setup publishes host port **8080**, sets
`OPENMED_PROFILE=prod`, and persists the image user's cache directory
(`/home/nonroot/.cache`, holding the OpenMed and Hugging Face caches) in the
`openmed-cache` named volume so downloads are reused across restarts. The image
runs as the non-root UID/GID `65532`.
`OPENMED_CACHE_DIR` is also passed through for data and deployment workflows
that explicitly read it; it is not a generic `OpenMedConfig.cache_dir`
override.

The checked-in Compose port mapping listens on the host's interfaces. Treat it
as network exposure: for local-only troubleshooting, change the mapping to
`127.0.0.1:8080:8080`. Before intentional network exposure, configure
authentication, TLS, and the trusted-host allowlist.

```bash
docker compose up -d
```

Verify the service started correctly:

```bash
docker compose ps
# The STATUS column should show "(healthy)"
```

Stop the container:

```bash
docker compose down
```

To remove the persisted model cache too, delete the named volume:

```bash
docker compose down --volumes
```

Smoke check:

```bash
curl http://127.0.0.1:8080/health
```

Optional values such as `HF_TOKEN`, `OPENMED_PROFILE`,
`OPENMED_CACHE_DIR`, `OPENMED_SERVICE_PRELOAD_MODELS`, and
`OPENMED_SERVICE_MAX_RESIDENT_MODELS`, `OPENMED_SERVICE_CORS_ORIGINS`, and
`OPENMED_SERVICE_TRUSTED_HOSTS` can be supplied from a local `.env` file.
Keep `.env` ignored and never commit secrets to version control.

### Local shadow evaluation

On an offline service (`OPENMED_OFFLINE=1`), add the cached candidate ID to
`OPENMED_SERVICE_SERVED_MODELS`, set `OPENMED_SERVICE_SHADOW_MODEL` to that
ID and set `OPENMED_SERVICE_SHADOW_SAMPLE_RATE` to a fraction from 0 to 1.
The default rate is 0. Model-count and memory limits must accommodate the
candidate alongside the active model. Startup checks the configured warm set,
and each sampled request checks the then-current residency.

After a successful `POST /pii/deidentify` response, the service can run the
same request settings against the candidate in memory. The caller sees only
the active result. Each process allows one background comparison, drops extra
samples, and applies the requesting principal's admission and concurrency limits.
When metrics are enabled, `openmed_service_shadow_total` counts comparisons,
exact and overlapping spans, active-only and candidate-only spans, missed
direct identifiers, and skipped or failed comparisons. Its labels are fixed.
