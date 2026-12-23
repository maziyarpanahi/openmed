# OpenMed TypeScript REST Client

Dependency-light TypeScript client for the OpenMed REST service. It uses the
global `fetch` implementation by default and also accepts an injected fetch for
Node runtimes and tests.

The client is generated from the service's OpenAPI document,
`docs/api/openapi.json`, by `scripts/generate_rest_clients.py`. Every OpenAPI
operation has exactly one method on `OpenMedClient`, and every request,
response and component schema has one exported type, in
`src/rest.generated.ts`. A small hand-written runtime, `src/runtime.ts`, holds
the transport, the error envelope, the NDJSON stream reader and the governed
workflow runtime and polling that the generated methods call. Upgrading from
the 4.x client: see
[Generated clients](https://github.com/maziyarpanahi/openmed/blob/master/docs/migration/4.3-to-5.0.md#generated-clients-typescript)
for the call mapping.

## Install

The package is published to npm as `@openmed/rest-client`, with the same
version as the `openmed` Python package:

```bash
npm install @openmed/rest-client
```

It is an ES module with bundled type declarations, has no runtime
dependencies, and needs Node.js 20 or later (or a browser) for the global
`fetch` and Web Crypto APIs. The published tarball contains only
`package.json`, `dist/`, this README and the Apache-2.0 `LICENSE`.

From a checkout of this repository:

```bash
npm install ./clients/typescript
```

## Methods

Method names come from the OpenAPI operation ids: the route suffix that
FastAPI appends and a trailing `_route` are dropped, and the rest is
camel-cased, so `pii_deidentify_pii_deidentify_post` becomes `piiDeidentify`.
Arguments follow one order: path parameters as positional strings, then the
JSON body, then an object with the query and header parameters (query
parameters keep their wire names, header parameters are camel-cased, so
`Idempotency-Key` is `idempotencyKey`), then per-call options with an
`AbortSignal`.

| Method | Route |
| --- | --- |
| `analyze(body)` | `POST /analyze` |
| `brief(body)` | `POST /brief` |
| `cohortResolve(body)` | `POST /cohort/resolve` |
| `startSmartBackendIngestion(body, { idempotencyKey })` | `POST /fhir/smart-backend/ingestions` |
| `smartBackendIngestionStatus(jobId)` | `GET /fhir/smart-backend/ingestions/{job_id}` |
| `smartBackendIngestionSummary(jobId)` | `GET /fhir/smart-backend/ingestions/{job_id}/summary` |
| `ground(body)` | `POST /ground` |
| `health()` | `GET /health` |
| `createJob(body, { idempotencyKey })` | `POST /jobs` |
| `getJob(jobId)` | `GET /jobs/{job_id}` |
| `livez()` | `GET /livez` |
| `loadedModels()` | `GET /models/loaded` |
| `unloadModels(body)` | `POST /models/unload` |
| `omopLoad(body)` | `POST /omop/load` |
| `piiDeidentify(body, { include_receipt })` | `POST /pii/deidentify` |
| `piiDeidentifyStream(body)` | `POST /pii/deidentify/stream` |
| `piiExtract(body)` | `POST /pii/extract` |
| `piiExtractStream(body)` | `POST /pii/extract/stream` |
| `privacyGatewayComplete(body)` | `POST /privacy-gateway/complete` |
| `profile(body)` | `POST /profile` |
| `readyz()` | `GET /readyz` |
| `capabilities()` | `GET /v1/capabilities` |
| `fixedOptionDecision(body, { include_receipt })` | `POST /v1/decisions` |
| `listJourneyResources(params)` | `GET /v1/journey/resources` |
| `privateSystemOne(body)` | `POST /v1/systemone` |
| `workflowCancel(body, options)` | `POST /v1/workflows/cancel` |
| `workflowPreflight(body, options)` | `POST /v1/workflows/preflight` |
| `workflowPreview(body, options)` | `POST /v1/workflows/preview` |
| `workflowReviewReceipts(body, options)` | `POST /v1/workflows/review-receipts` |
| `workflowStatus(body, options)` | `POST /v1/workflows/status` |

`pollWorkflow(reference, options)` is a runtime helper that repeats
`POST /v1/workflows/status` until the run waits for review, completes or
aborts.

Response types are exactly what the OpenAPI document declares. Routes whose
document response is a free-form JSON object (for example `analyze`,
`piiExtract`, `getJob`) return `Record<string, unknown>`-based types, so narrow
the fields you read.

Workflow methods (`workflowPreflight`, `workflowPreview`, `workflowStatus`,
`workflowReviewReceipts`, `workflowCancel`) validate the existing HTTP contract
and return immutable `WorkflowSnapshot` metadata. They reject unknown fields,
versions, malformed JSON, mismatched action/run/workflow bindings and invalid
preview or effect commitments. Server custody still owns authorization and
approval verification. `pollWorkflow` stops at review, completion or abortion.

Inspection makes one request by default. `maxAttempts` explicitly permits at
most three inspection attempts for transport failures or declared temporary
service failures. Receipt submission and cancellation intent always make one
attempt; an unknown outcome requires inspecting status before an explicit next
step. `WorkflowClientError` preserves a controlled code, HTTP status, safe
correlation ID and `mutationOutcome`; it discards raw messages, details and
credential-bearing transport errors. Generic service calls reject with
`OpenMedApiError`.

## Development

```bash
cd clients/typescript
npm ci
npm run generate:check   # fails when src/rest.generated.ts is stale
npm run typecheck
npm run build
npm run test:workflow
npm run test:decisions
npm run test:rest
npm run api:check
```

After `docs/api/openapi.json` changes, regenerate the client with
`npm run generate` (it runs `python3 scripts/generate_rest_clients.py` from
the repository root, which needs only the Python standard library), then
refresh the API baseline. Never edit `src/rest.generated.ts` by hand.

Drift is caught twice, both offline. The `typescript-rest-client` CI job runs
`npm run generate:check` on every pull request before it builds, and
`tests/unit/service/test_typescript_client_parity.py` renders the client in
memory and diffs it against the committed file. Either fails, naming
`clients/typescript/src/rest.generated.ts`, when the file was edited by hand or
when `docs/api/openapi.json` changed without a regeneration.

### Public API baseline

`api/rest-client.api.d.ts` records the package's public surface: the
declarations `tsc` emits for every source file, including the generated REST
client and Journey workflow types, re-printed without comments and
concatenated in file order. `npm run api:check` fails when a change to an
exported name, request or response field, parameter or return type is not
reflected in the baseline; doc-comment edits do not affect it. CI runs the
check with the client tests. After an intended API change, review the diff and
refresh the baseline in the same commit:

```bash
npm run api:update
git diff api/rest-client.api.d.ts
```

## Usage

```ts
import { OpenMedApiError, OpenMedClient } from "@openmed/rest-client";

const client = new OpenMedClient({
  baseUrl: "http://localhost:8080",
});

const health = await client.health();
const analysis = await client.analyze({
  text: "Patient started imatinib for CML.",
  model_name: "disease_detection_superclinical",
  confidence_threshold: 0.25,
  aggregation_strategy: "simple",
  keep_alive: "5m",
});

const grounded = await client.ground({
  text: "Aspirin 81 mg daily",
  systems: ["rxnorm"],
  source_language: "en",
  offline: true,
});

const pii = await client.piiExtract({
  text: "Paciente: Maria Garcia, DNI: 12345678Z",
  lang: "es",
  use_smart_merging: true,
});

const deidentified = await client.piiDeidentify(
  {
    text: "Paciente: Maria Garcia, DNI: 12345678Z",
    method: "mask",
    lang: "es",
    keep_mapping: true,
  },
  { include_receipt: true },
);
console.log(deidentified.deidentified_text, deidentified.receipt?.decision);

const stream = await client.piiDeidentifyStream({
  text: "Paciente: Maria Garcia, DNI: 12345678Z",
  method: "mask",
  lang: "es",
  chunk_size: 1024,
});
for await (const event of stream) {
  if (event.type === "chunk") {
    consumeRedactedText(String(event.redacted_text ?? ""));
  }
}

const job = await client.createJob({
  documents: [
    { id: "note-1", text: "Paciente: Maria Garcia, DNI: 12345678Z" },
  ],
  method: "mask",
  webhook: {
    url: "https://pipeline.example.com/openmed/jobs",
    secret: "replace-with-shared-secret",
  },
});
const jobStatus = await client.getJob(String(job.id));

const facts = await client.listJourneyResources({
  resource_type: "fact",
  purpose: "care_review",
  first: 20,
  fields: "subject_id,concept,assertion",
});
if (facts.state === "success") {
  for (const fact of facts.resources) consumeStructuredFact(fact.data);
}

// The fixed Journey workflows are resource types of the same route.
import { JOURNEY_WORKFLOW_RESOURCE_TYPES } from "@openmed/rest-client";
const cohort = await client.listJourneyResources({
  resource_type: JOURNEY_WORKFLOW_RESOURCE_TYPES.cohort,
  purpose: "analytics",
});

// POST /v1/decisions accepts the OpenMed body and an OpenAI-compatible
// Decisions body, and answers in the shape it received.
const decision = await client.fixedOptionDecision({
  mode: "fixed_choice",
  input_text: "Synthetic review priority is urgent.",
  options: ["urgent", "routine"],
});
const answers = await client.fixedOptionDecision({
  model: "openmed/deterministic-fixed-option",
  input: "Synthetic review priority is urgent.",
  questions: [{ type: "predicate", name: "urgent" }],
});

await client.unloadModels({ model_name: "disease_detection_superclinical" });
await client.unloadModels({ all: true });
```

Start and inspect a SMART backend-services bulk ingestion job:

```ts
const job = await client.startSmartBackendIngestion({
  fhir_base_url: "https://fhir.example.org",
  token_url: "https://auth.example.org/token",
  client_id: "openmed-backend-client",
  private_key_pem: process.env.SMART_PRIVATE_KEY_PEM ?? "",
  output_dir: "/secure/openmed/deidentified",
  max_inflight_downloads: 2,
});

const status = await client.smartBackendIngestionStatus(String(job.job_id));
const summary = await client.smartBackendIngestionSummary(String(job.job_id));
```

Pass `{ idempotencyKey }` as the second argument to make a retried start
return the original job instead of starting a second export. Keep one key per
logical start, for example a UUID generated before the first attempt:

```ts
const retryKey = crypto.randomUUID();
const job = await client.startSmartBackendIngestion(request, {
  idempotencyKey: retryKey,
});
```

Inject `fetch` in tests or runtimes that do not expose it globally, or to add
authentication headers:

```ts
const client = new OpenMedClient({
  baseUrl: "http://localhost:8080",
  fetch: async (input, init) => fetch(input, init),
});
```

## Example

[`examples/deidentify.mjs`](examples/deidentify.mjs) exports `run({ fetch })`,
which de-identifies one note and turns an `OpenMedApiError` into a result keyed
by its `code` (for example `validation_error`, or `rate_limited`,
`service_busy` and `timeout`, which are worth retrying). Pass any `fetch`, such
as a stub in tests, or run it against a local service after building the
client:

```bash
cd clients/typescript
npm run build
OPENMED_BASE_URL=http://localhost:8080 node examples/deidentify.mjs
node --test tests/example.test.mjs  # offline, stubbed fetch
```

## Error Handling

Non-2xx responses throw `OpenMedApiError`. The error preserves the REST
service envelope, including `error.code`, `error.message`, and `error.details`.

```ts
try {
  await client.piiDeidentify({ text: "   ", method: "mask" });
} catch (error) {
  if (error instanceof OpenMedApiError) {
    console.error(error.status);
    console.error(error.code);
    console.error(error.message);
    console.error(error.details);
    console.error(error.envelope.error.code);
    console.error(error.envelope.error.message);
  }
}
```

A response that is not a service envelope (for example a proxy error page)
becomes code `http_error` with `details` set to `null`; its body is never kept.

Streaming methods return an `EventStream`, a single-use async iterable of
`StreamEvent` objects. Each NDJSON line must be a JSON object with a non-empty
`type`; one event may be at most `maxStreamEventBytes` (4 MiB by default, set
in the client options) and the stream itself is read incrementally. Leaving a
`for await` loop early cancels the response body. Stream errors name the route
and never echo event content.

The underlying service envelope has this shape:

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

## Governed workflow inspection

```ts
import { OpenMedClient, WorkflowClientError } from "@openmed/rest-client";

const client = new OpenMedClient({ baseUrl: "http://127.0.0.1:8080" });
const reference = {
  schema_version: "openmed.service.workflow_request.v1" as const,
  run_id: "run_" + "1".repeat(32),
  workflow_id: "workflow:test.example/review@1.0.0",
  action_digest: "sha256:" + "2".repeat(64),
  expected_state_digest: null,
  request_id: null,
};
const stop = new AbortController();
try {
  const snapshot = await client.pollWorkflow(reference, {
    maxRequests: 20, timeoutMs: 60000, intervalMs: 1000, signal: stop.signal,
  });
  console.log(snapshot.phase, snapshot.committed_effect_count);
  // A waiting-review snapshot requires an external reviewer; it is no approval.
} catch (error) {
  if (error instanceof WorkflowClientError) console.log(error.code);
  else throw error;
}
// stop.abort() stops local waiting and observation. Request server cancellation
// separately with workflowCancel and a fresh state digest + random request ID.
```

Per-request deadlines are at most 30 seconds; polling allows at most 100 actual
status requests and a five-minute deadline. `AbortSignal` interrupts waiting,
body reads and pending fetch observation, including an injected fetch that ignores
the signal. It cannot retract a request already sent. Cancellation intent does
not roll back committed effects. A parsed receipt cannot prove its custody;
only submit an already issued, consumed receipt from the trusted application.
The v2 receipt has only action/token digests, an `approved` code and its schema
version. Role and timestamp claims are rejected; authority remains in trusted
server custody.

Successful replies are limited to 256 KiB, eight container levels, 4,096 values
and 128 effects. Requests are limited to 64 KiB. SHA-256 checks use standard
Web Crypto (`crypto.subtle`), available in modern browsers and Node runtimes.
No dependency, server, issuer or clinical dispatcher is added.

Offline native SDK controls after building the SDK:

```bash
node --test clients/typescript/tests/workflow-client.test.mjs
```

Run from the repository root. An external build directory can be selected with
`OPENMED_WORKFLOW_CLIENT_DIST`. The tests use the same frozen synthetic JSON
vectors as Python and make no network requests.

Workflow mutations use one transport attempt. A successful review-receipt acknowledgement must match the submitted metadata digest; cancellation must report a cancellation request or an aborted phase. A transport callback cannot declare a mutation refused: without a validated server refusal, reconcile an unknown result by inspection before taking any further action. Diagnostic fields contain only closed codes, bounded status and correlation identifiers, and a validated last snapshot.
