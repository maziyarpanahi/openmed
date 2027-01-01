import assert from "node:assert/strict";
import test from "node:test";

import {
  type EvidenceRef,
  OPENMED_SPAN_SCHEMA_VERSION,
  OpenMedSidecarError,
  OpenMedTauriClient,
  type OpenMedSpan,
  type SidecarDeidentifyOptions,
  type SidecarDeidentifyResult,
  type TauriInvoke,
} from "../../js/openmedkit-tauri/src/client";

test("typed client sends de-identification options to the Tauri command", async () => {
  const calls: Array<{ command: string; args?: Record<string, unknown> }> = [];
  const expected: SidecarDeidentifyResult = {
    deidentifiedText: "Patient [NAME] called [PHONE].",
    spans: [],
  };
  const invoke: TauriInvoke = async <T>(
    command: string,
    args?: Record<string, unknown>,
  ): Promise<T> => {
    calls.push(args === undefined ? { command } : { command, args });
    return expected as T;
  };
  const client = new OpenMedTauriClient(invoke);

  const result = await client.deidentify("Patient Rowan Hale called 555-0100.", {
    policy: "hipaa_safe_harbor",
    deterministicOnly: true,
  });

  assert.deepEqual(result, expected);
  assert.deepEqual(calls, [
    {
      command: "openmed_sidecar_deidentify",
      args: {
        request: {
          text: "Patient Rowan Hale called 555-0100.",
          options: {
            policy: "hipaa_safe_harbor",
            deterministicOnly: true,
          },
        },
      },
    },
  ]);
});

test("a sidecar killed mid-request becomes a clean host error", async () => {
  const client = new OpenMedTauriClient(async () => {
    throw {
      code: "SIDECAR_TERMINATED",
      message: "Synthetic patient Rowan Hale was in the failed request.",
    };
  });

  await assert.rejects(
    client.deidentify("Synthetic patient note"),
    (error: unknown) => {
      assert.ok(error instanceof OpenMedSidecarError);
      assert.equal(error.code, "SIDECAR_TERMINATED");
      assert.equal(
        error.message,
        "The OpenMed sidecar terminated before responding.",
      );
      return true;
    },
  );
});

test("artifact refusals keep only the code and a safe reason", async () => {
  for (const [code, reason, message] of [
    [
      "SIDECAR_ARTIFACT_MISMATCH",
      "model_file_digest_mismatch",
      "An OpenMed sidecar artifact does not match its manifest.",
    ],
    [
      "SIDECAR_ARTIFACT_MISSING",
      "sidecar_missing",
      "A required OpenMed sidecar artifact is missing.",
    ],
    [
      "SIDECAR_ARTIFACT_INCOMPATIBLE",
      "platform_mismatch",
      "The OpenMed sidecar bundle is not compatible with this host.",
    ],
    [
      "SIDECAR_MANIFEST_INVALID",
      "manifest_not_canonical",
      "The OpenMed sidecar manifest is missing or invalid.",
    ],
    [
      "SIDECAR_NOT_RUNNING",
      "host_terminated",
      "The OpenMed sidecar has been stopped by the host.",
    ],
  ] as const) {
    const client = new OpenMedTauriClient(async () => {
      throw {
        code,
        reason,
        message: "/private/rowan@example.test/models/config.json changed",
      };
    });
    await assert.rejects(client.ping(), (error: unknown) => {
      assert.ok(error instanceof OpenMedSidecarError);
      assert.equal(error.code, code);
      assert.equal(error.reason, reason);
      assert.equal(error.message, message);
      assert.ok(!error.message.includes("rowan@example.test"));
      return true;
    });
  }
});

test("reasons that are not stable codes are dropped", async () => {
  const client = new OpenMedTauriClient(async () => {
    throw {
      code: "SIDECAR_PROTOCOL",
      reason: "Synthetic patient Rowan Hale",
    };
  });
  await assert.rejects(client.ping(), (error: unknown) => {
    assert.ok(error instanceof OpenMedSidecarError);
    assert.equal(error.code, "SIDECAR_PROTOCOL");
    assert.equal(error.reason, undefined);
    return true;
  });
});

test("renderer input cannot select a model path", async () => {
  let invocationCount = 0;
  const client = new OpenMedTauriClient(async () => {
    invocationCount += 1;
    throw new Error("must not invoke");
  });
  const untrustedOptions = {
    modelName: "/private/rowan@example.test/model",
  } as unknown as SidecarDeidentifyOptions;

  await assert.rejects(
    client.deidentify("Synthetic note", untrustedOptions),
    (error: unknown) => {
      assert.ok(error instanceof OpenMedSidecarError);
      assert.equal(error.code, "INVALID_REQUEST");
      assert.ok(!error.message.includes("rowan@example.test"));
      return true;
    },
  );
  assert.equal(invocationCount, 0);
});

test("malformed or overlapping span responses fail closed", async () => {
  const overlapping = [
    span({ start: 0, end: 3 }),
    span({ start: 2, end: 4 }),
  ];
  const client = new OpenMedTauriClient(async <T>(): Promise<T> => {
    return {
      deidentifiedText: "[NAME]",
      spans: overlapping,
    } as T;
  });

  await assert.rejects(client.deidentify("ABCD"), (error: unknown) => {
    assert.ok(error instanceof OpenMedSidecarError);
    assert.equal(error.code, "SIDECAR_PROTOCOL");
    return true;
  });
});

test("span offsets use the documented Unicode code-point coordinate space", async () => {
  const expected = {
    deidentifiedText: "🧬[NAME]",
    spans: [span({ start: 1, end: 2 })],
  };
  const client = new OpenMedTauriClient(async <T>(): Promise<T> => expected as T);

  const result = await client.deidentify("🧬A");

  assert.deepEqual(result, expected);
});

test("span evidence is a list of value-free EvidenceRef locators", async () => {
  const locator: EvidenceRef = {
    digest:
      "hmac-sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    evidence_type: "text",
    kind: "text_span",
    location: { end: 1, start: 0 },
    schema_version: 1,
  };
  const expected = {
    deidentifiedText: "[NAME]",
    spans: [span({ evidence: [locator] })],
  };
  const accepted = new OpenMedTauriClient(
    async <T>(): Promise<T> => expected as T,
  );

  assert.equal(OPENMED_SPAN_SCHEMA_VERSION, 2);
  const result = await accepted.deidentify("A");
  assert.deepEqual(result, expected);
  assert.notEqual(result.spans[0]?.evidence[0], locator);

  const rejected: unknown[] = [
    {},
    { rule: "synthetic" },
    [{ ...locator, text: "Rowan Hale" }],
    [{ ...locator, kind: "digest" }],
    [{ ...locator, location: { end: 0, start: 0 } }],
    [{ ...locator, digest: "hmac-sha256:Rowan" }],
    ["text_span"],
  ];
  for (const evidence of rejected) {
    const client = new OpenMedTauriClient(async <T>(): Promise<T> => {
      return {
        deidentifiedText: "[NAME]",
        spans: [{ ...span(), evidence }],
      } as T;
    });
    await assert.rejects(client.deidentify("A"), { code: "SIDECAR_PROTOCOL" });
  }
  const storedV1 = new OpenMedTauriClient(async <T>(): Promise<T> => {
    return {
      deidentifiedText: "[NAME]",
      spans: [{ ...span(), schema_version: 1 }],
    } as T;
  });
  await assert.rejects(storedV1.deidentify("A"), { code: "SIDECAR_PROTOCOL" });
});

test("ping and shutdown responses are validated", async () => {
  const client = new OpenMedTauriClient(async <T>(command: string): Promise<T> => {
    return (command === "openmed_sidecar_ping"
      ? { offline: false, protocolVersion: 1 }
      : { shutdown: false }) as T;
  });

  await assert.rejects(client.ping(), { code: "SIDECAR_PROTOCOL" });
  await assert.rejects(client.shutdown(), { code: "SIDECAR_PROTOCOL" });
});

function span(overrides: Partial<OpenMedSpan> = {}): OpenMedSpan {
  return {
    schema_version: 2,
    doc_id: "synthetic-tauri-test",
    start: 0,
    end: 1,
    text_hash:
      "hmac-sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    entity_type: "person",
    canonical_label: "NAME",
    policy_label: "DIRECT_IDENTIFIER",
    regulatory_tags: [],
    score: 0.9,
    detector: "synthetic-test",
    evidence: [],
    action: "mask",
    replacement: "[NAME]",
    reversible_id: null,
    section: null,
    metadata: {},
    ...overrides,
  };
}
