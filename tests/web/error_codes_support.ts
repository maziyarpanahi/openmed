// Shared helpers for tests/fixtures/parity/error_codes_v1.json: the fixture's
// types and the web triggers that raise each scenario whose `web` cell is
// `required`. Used by test_error_codes.spec.ts and the contract-gate reporter.
import {
  decidePortablePolicy,
  deidentify,
  extractPii,
  hmacTextHash,
  loadOnnxModel,
  loadPortablePolicy,
  loadTokenClassificationPipeline,
  setOfflineOnly,
  type OpenMedErrorCode,
  type RawTransformersRuntime,
} from "../../js/openmedkit-web/src/index";

export interface Cell {
  status: "required" | "pending" | "not_applicable";
  entry?: string[];
  today?: string;
  reason?: string;
}

export interface Scenario {
  id: string;
  summary: string;
  code: OpenMedErrorCode;
  inputs: Record<string, unknown>;
  runtimes: Record<string, Cell>;
}

export interface CodeEntry {
  code: string;
  retryable: boolean;
  scenarios: string[];
}

export interface Vectors {
  schema: string;
  schema_version: number;
  synthetic: boolean;
  codes: CodeEntry[];
  scenarios: Scenario[];
}

/** A Transformers.js runtime whose local model files are all missing. */
export function emptyCacheRuntime(): RawTransformersRuntime {
  return {
    env: { allowLocalModels: false, allowRemoteModels: true },
    pipeline: async () => {
      throw new Error("synthetic: no local model files");
    },
  };
}

export type Trigger = (inputs: Record<string, any>) => unknown;

/** Web triggers, one list per scenario id; each must throw the scenario code. */
export const WEB_TRIGGERS: Readonly<Record<string, readonly Trigger[]>> = {
  empty_hash_secret: [
    (inputs) =>
      extractPii("Synthetic text", { pipeline: () => [], hashSecret: inputs.secret }),
    (inputs) =>
      deidentify("Synthetic text", { pipeline: () => [], hashSecret: inputs.secret }),
    (inputs) => hmacTextHash("Synthetic text", inputs.secret),
  ],
  invalid_offsets: [
    (inputs) =>
      decidePortablePolicy(loadPortablePolicy("hipaa_safe_harbor"), "x".repeat(inputs.text_length), [
        { label: "PERSON", start: inputs.start, end: inputs.end, confidence: 0.9 },
      ]),
  ],
  unknown_policy_profile: [(inputs) => loadPortablePolicy(inputs.profile)],
  model_missing_offline: [
    // A local path whose files are missing, as the vector describes.
    async (inputs) => {
      setOfflineOnly(inputs.offline);
      try {
        await loadTokenClassificationPipeline(`/models/${inputs.model_id}`, {
          runtime: emptyCacheRuntime(),
        });
      } finally {
        setOfflineOnly(false);
      }
    },
    // The Hub id itself: offline-only mode refuses it before any lookup.
    async (inputs) => {
      setOfflineOnly(inputs.offline);
      try {
        await loadOnnxModel(inputs.model_id, { runtime: emptyCacheRuntime() });
      } finally {
        setOfflineOnly(false);
      }
    },
  ],
};

/** Input strings long enough that an error message must not echo them. */
export function inputValues(inputs: Record<string, unknown>): string[] {
  return Object.values(inputs)
    .filter((value): value is string => typeof value === "string" && value.length >= 3);
}
