import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

// Transport behaviour of the generated client against synthetic responses.
const dist = process.env.OPENMED_WORKFLOW_CLIENT_DIST ?? fileURLToPath(new URL("../dist", import.meta.url));
const { JOURNEY_WORKFLOW_RESOURCE_TYPES, OpenMedApiError, OpenMedClient } = await import(pathToFileURL(resolve(dist, "index.js")));
const openapi = JSON.parse(await readFile(new URL("../../../docs/api/openapi.json", import.meta.url), "utf8"));

const BASE_URL = "http://test.example/base";
const CANARY = "PRIVATE-CANARY-0000";

function recorder(respond = () => json({})) {
  const calls = [];
  const fetch = async (url, init) => {
    calls.push({ url, init });
    return respond(url, init);
  };
  return { calls, client: new OpenMedClient({ baseUrl: `${BASE_URL}/`, fetch }) };
}

function json(body, status = 200) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function ndjson(chunks, contentType = "application/x-ndjson") {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    }),
    { status: 200, headers: { "Content-Type": contentType } },
  );
}

async function collect(stream) {
  const events = [];
  for await (const event of stream) events.push(event);
  return events;
}

test("every OpenAPI operation has exactly one client method", () => {
  const operations = Object.entries(openapi.paths).flatMap(([path, item]) =>
    Object.keys(item).filter((key) => ["get", "post", "put", "patch", "delete"].includes(key)).map((method) => `${method} ${path}`),
  );
  const methods = Object.getOwnPropertyNames(OpenMedClient.prototype).filter((name) => name !== "constructor");
  assert.equal(methods.length, operations.length);
  assert.equal(new Set(methods).size, methods.length);
});

test("plain JSON calls send the documented method, path and body", async () => {
  const { calls, client } = recorder(() => json({ entities: [] }));
  assert.deepEqual(await client.analyze({ text: "synthetic note" }), { entities: [] });
  assert.deepEqual(await client.health(), { entities: [] });

  assert.equal(calls[0].url, `${BASE_URL}/analyze`);
  assert.equal(calls[0].init.method, "POST");
  assert.equal(calls[0].init.headers.accept, "application/json");
  assert.equal(calls[0].init.headers["content-type"], "application/json");
  assert.deepEqual(JSON.parse(calls[0].init.body), { text: "synthetic note" });
  assert.equal(calls[1].url, `${BASE_URL}/health`);
  assert.equal(calls[1].init.method, "GET");
  assert.equal(calls[1].init.body, undefined);
  assert.equal(calls[1].init.headers["content-type"], undefined);
});

test("path parameters are percent-encoded and dot segments never leave the client", async () => {
  const { calls, client } = recorder();
  await client.getJob("job/1 2");
  await client.smartBackendIngestionSummary("ingest?x");
  assert.equal(calls[0].url, `${BASE_URL}/jobs/job%2F1%202`);
  assert.equal(calls[1].url, `${BASE_URL}/fhir/smart-backend/ingestions/ingest%3Fx/summary`);

  for (const value of ["", ".", ".."]) {
    await assert.rejects(client.getJob(value), (error) => {
      assert.match(error.message, /path parameter job_id/);
      return true;
    });
  }
  assert.equal(calls.length, 2);
});

test("query and header parameters are sent only when set", async () => {
  const { calls, client } = recorder();
  await client.piiDeidentify({ text: "synthetic" });
  await client.piiDeidentify({ text: "synthetic" }, { include_receipt: true });
  await client.createJob({ documents: [{ text: "synthetic" }] }, { idempotencyKey: "retry-key-1" });
  await client.createJob({ documents: [{ text: "synthetic" }] });
  await client.listJourneyResources({ resource_type: "cohort", first: 5, namespace: null });

  assert.equal(calls[0].url, `${BASE_URL}/pii/deidentify`);
  assert.equal(calls[1].url, `${BASE_URL}/pii/deidentify?include_receipt=true`);
  assert.equal(calls[2].init.headers["idempotency-key"], "retry-key-1");
  assert.equal("idempotency-key" in calls[3].init.headers, false);
  assert.equal(calls[4].url, `${BASE_URL}/v1/journey/resources?resource_type=cohort&first=5`);
});

test("all Journey workflows use the generated list operation", async () => {
  const { calls, client } = recorder();
  const workflows = Object.values(JOURNEY_WORKFLOW_RESOURCE_TYPES);
  assert.deepEqual(workflows, ["journey", "cohort", "dataset", "registry", "measure", "trial_review"]);
  for (const resource_type of workflows) {
    await client.listJourneyResources({ resource_type, first: 3 });
    assert.equal(calls.at(-1).url, BASE_URL + "/v1/journey/resources?resource_type=" + resource_type + "&first=3");
  }
});

test("both decision shapes use the one POST /v1/decisions method", async () => {
  const { calls, client } = recorder(() => json({ model: "synthetic", answers: {} }));
  await client.fixedOptionDecision({ mode: "boolean_choice", input_text: "synthetic", options: ["yes", "no"] });
  await client.fixedOptionDecision({ model: "synthetic", input: "synthetic", questions: [] });
  assert.deepEqual(calls.map((call) => call.url), [
    `${BASE_URL}/v1/decisions`,
    `${BASE_URL}/v1/decisions`,
  ]);
});

test("the abort signal reaches fetch", async () => {
  const { calls, client } = recorder();
  const controller = new AbortController();
  await client.readyz({ signal: controller.signal });
  assert.equal(calls[0].init.signal, controller.signal);
});

test("error envelopes become OpenMedApiError and unknown bodies are not retained", async () => {
  const envelope = { error: { code: "validation_error", message: "Synthetic failure", details: [{ field: "text", message: "required", type: "missing" }] } };
  const { client } = recorder(() => json(envelope, 422));
  await assert.rejects(client.analyze({ text: "" }), (error) => {
    assert.ok(error instanceof OpenMedApiError);
    assert.equal(error.status, 422);
    assert.equal(error.code, "validation_error");
    assert.deepEqual(error.details, envelope.error.details);
    return true;
  });

  const proxy = recorder(() => new Response(`<html>${CANARY}</html>`, { status: 502, headers: { "Content-Type": "text/html" } }));
  await assert.rejects(proxy.client.analyze({ text: "synthetic" }), (error) => {
    assert.ok(error instanceof OpenMedApiError);
    assert.equal(error.code, "http_error");
    assert.equal(error.details, null);
    assert.ok(!JSON.stringify(error.envelope).includes(CANARY));
    return true;
  });
});

test("NDJSON streams decode events split across chunks", async () => {
  const { calls, client } = recorder(() => ndjson([
    '{"type":"spans","spans":[{"start":0,"end":4}]}\n{"ty',
    'pe":"progress","processed":1}\n\n',
    '{"type":"done"}',
  ]));
  const stream = await client.piiExtractStream({ text: "synthetic" });
  assert.deepEqual(await collect(stream), [
    { type: "spans", spans: [{ start: 0, end: 4 }] },
    { type: "progress", processed: 1 },
    { type: "done" },
  ]);
  assert.equal(calls[0].init.headers.accept, "application/x-ndjson");
  assert.equal(calls[0].url, `${BASE_URL}/pii/extract/stream`);
  await assert.rejects(collect(stream), /already consumed/);
});

test("NDJSON streams reject malformed, untyped and oversized events without echoing them", async () => {
  for (const [chunks, pattern] of [
    [[`{"type":"spans","text":"${CANARY}"`], /not valid JSON/],
    [[`["${CANARY}"]\n`], /not a JSON object/],
    [[`{"spans":["${CANARY}"]}\n`], /has no type/],
  ]) {
    const { client } = recorder(() => ndjson(chunks));
    const stream = await client.piiDeidentifyStream({ text: "synthetic" });
    await assert.rejects(collect(stream), (error) => {
      assert.match(error.message, pattern);
      assert.ok(!error.message.includes(CANARY));
      return true;
    });
  }

  const fetch = async () => ndjson([`{"type":"spans","pad":"${"x".repeat(64)}"}\n`]);
  const bounded = new OpenMedClient({ baseUrl: BASE_URL, fetch, maxStreamEventBytes: 32 });
  await assert.rejects(collect(await bounded.piiDeidentifyStream({ text: "synthetic" })), /exceeds 32 bytes/);
  assert.throws(() => new OpenMedClient({ baseUrl: BASE_URL, fetch, maxStreamEventBytes: 0 }), /maxStreamEventBytes/);
});

test("NDJSON routes reject non-NDJSON success bodies and map error envelopes", async () => {
  const wrongType = recorder(() => ndjson(['{"type":"done"}\n'], "application/json"));
  await assert.rejects(wrongType.client.piiExtractStream({ text: "synthetic" }), /non-NDJSON response/);

  const refused = recorder(() => json({ error: { code: "service_busy", message: "Synthetic", details: null } }, 503));
  await assert.rejects(refused.client.piiExtractStream({ text: "synthetic" }), (error) => error instanceof OpenMedApiError && error.code === "service_busy");
});

test("constructor rejects an empty base URL", () => {
  assert.throws(() => new OpenMedClient({ baseUrl: "  ", fetch: async () => json({}) }), /non-empty baseUrl/);
});
