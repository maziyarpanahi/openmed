// Web case checks for the contract-gate reporter (contract_gate_reporter.ts).
//
// One checker per fixture whose `web` cell in contract_gate.json is
// `required`. A checker prepares the fixture once and returns one check per
// case group; a check throws ContractCaseFailure with a snake_case reason
// code, never a value, when the web package disagrees with the case. The
// harnesses are shared with each fixture's own web spec.
import { createHash, createHmac } from "node:crypto";
import { posix } from "node:path";
import { isDeepStrictEqual } from "node:util";

import { parseModelCatalogJsonl, type ModelCatalogFilter } from "../../js/openmedkit-web/src/catalog";
import {
  acknowledgeNotice,
  disclaimerById,
  disclaimerForCapability,
  disclaimerForTier,
  regulatoryObligations,
  DecisionRuntimeError,
  EncoderDecisionRuntime,
  KitParityError,
  OPENMED_ERROR_CODES,
  OPENMED_ERROR_CODE_RETRYABLE,
  OpenMedError,
  PortablePolicyError,
  SDK_CONFIG_FIELDS,
  SdkConfigError,
  acceptKitParityResult,
  auditReportPayloads,
  canonicalAuditJson,
  createOrtDecisionEncoder,
  deidentify,
  loadPortablePolicy,
  openMedErrorCode,
  parseDecisionRequest,
  parseKitParityResult,
  parseSdkConfig,
  scalarToUtf16Offset,
  serializeKitParityResult,
  shiftIsoDate,
  spansToRedactedText,
  toKitParityResult,
  utf16ToScalarOffset,
  utf8ToScalarOffset,
  validateSdkConfig,
  verifyAuditReport,
  verifyKitParityResult,
  type KitParityResult,
  type OpenMedErrorCode,
  type RawTokenClassificationPipeline,
} from "../../js/openmedkit-web/src/index";
import { CrisisRouting } from "../../js/openmedkit-web/src/crisis-routing";
import { IDENTIFIER_VALIDATORS } from "../../js/openmedkit-web/src/validators";
import {
  LARGE_MAX_DAYS,
  dateVectorOffset,
  offsetFromDigest,
  patientKeyDigest,
  patientKeyOffsets,
  seedDigest,
  seedOffsets,
  type DateVector,
  type PatientVector,
  type Secret,
  type SeedVector,
  type Vectors as DateShiftVectors,
} from "./date_shift_support";
import {
  Tensor,
  WordLevelTokenizer,
  assertClose,
  configuration,
  tinySession,
  type Fixture as DecisionFixture,
} from "./decision_encoder_support";
import {
  WEB_TRIGGERS,
  inputValues,
  type CodeEntry,
  type Scenario,
  type Vectors as ErrorCodeVectors,
} from "./error_codes_support";
import {
  referenceName,
  validatorMismatches,
  webValidators,
  type VectorCase as IdentifierCase,
  type Vectors as IdentifierVectors,
} from "./identifier_validators_support";
import { webResult, type Vectors as KitParityVectors } from "./kit_parity_support";
import {
  decide,
  runLoadCase,
  type DecisionCase,
  type ErrorCase,
  type LoadCase,
  type Vectors as PortablePolicyVectors,
} from "./portable_policy_support";
import {
  EXPECTED_REASONS,
  keyMaterial,
  reportTexts,
  type VectorCase as ReceiptCase,
  type Vectors as ReceiptVectors,
} from "./receipt_verification_support";
import {
  messageLeakCandidates,
  type InvalidCase as SdkInvalidCase,
  type ValidCase as SdkValidCase,
} from "./sdk_config_support";
import {
  loadTokenizerClass,
  makeRunner,
  verify,
  type RuntimeSupport,
  type Vectors as TokenizerVectors,
} from "./tokenizer_conformance_support";

/** A case check failed with a controlled, value-free reason code. */
export class ContractCaseFailure extends Error {
  constructor(readonly reason: string) {
    super(reason);
    this.name = "ContractCaseFailure";
  }
}

/** Fail the current case with `reason` unless `condition` holds. */
export function expectCase(condition: unknown, reason: string): asserts condition {
  if (!condition) {
    throw new ContractCaseFailure(reason);
  }
}

/** Run `action` and return what it threw, failing the case when it returns. */
export function rejectionOf(action: () => unknown): unknown {
  try {
    action();
  } catch (error) {
    return error;
  }
  throw new ContractCaseFailure("rejection_not_raised");
}

/** Await `action` and return what it threw, failing the case when it resolves. */
export async function asyncRejectionOf(action: () => unknown): Promise<unknown> {
  try {
    await action();
  } catch (error) {
    return error;
  }
  throw new ContractCaseFailure("rejection_not_raised");
}

/** Run `action`, failing the case with `reason` when it throws. */
function attempt<T>(action: () => T, reason: string): T {
  try {
    return action();
  } catch {
    throw new ContractCaseFailure(reason);
  }
}

/** Await `action`, failing the case with `reason` when it rejects. */
async function attemptAsync<T>(action: () => Promise<T>, reason: string): Promise<T> {
  try {
    return await action();
  } catch {
    throw new ContractCaseFailure(reason);
  }
}

/** Read a repository-relative file. */
export type FixtureReader = (path: string) => Promise<Uint8Array>;

export interface CheckContext {
  /** Repository-relative path of the fixture being checked. */
  fixturePath: string;
  read: FixtureReader;
}

/** Checks one case group item; throws to fail the case. */
export type CaseCheck = (item: any, index: number) => void | Promise<void>;

export interface FixturePlan {
  /** One check per case-group key. A group without a check is not exercised. */
  groups: Record<string, CaseCheck>;
  /** Fixture-level reason codes, for example a stale companion asset. */
  errors?: string[];
}

/** Prepares the case checks for one fixture document. */
export type FixtureChecker = (
  document: any,
  context: CheckContext,
) => FixturePlan | Promise<FixturePlan>;

function sha256(text: string | Uint8Array): string {
  return createHash("sha256").update(text).digest("hex");
}

function sameUtf8(left: string, right: string): boolean {
  return Buffer.compare(Buffer.from(left, "utf8"), Buffer.from(right, "utf8")) === 0;
}

function closeEnough(actual: unknown, expected: unknown, tolerance: number): boolean {
  try {
    assertClose(actual, expected, tolerance, "$");
    return true;
  } catch {
    return false;
  }
}

/** Reason codes the offset_contract checker writes. */
export const OFFSET_CONTRACT_REASONS = [
  "span_count_mismatch",
  "offset_not_scalar_boundary",
  "grapheme_boundary_mismatch",
  "offset_unit_mismatch",
  "redaction_mismatch",
] as const;

interface OffsetCase {
  id: string;
  text: string;
  input_start: number;
  input_end: number;
  expected_start: number;
  expected_end: number;
  replacement: string;
  expected_redacted: string;
}

const OFFSET_HASH_SECRET = new Uint8Array(32).fill(0x5a);

/**
 * offset_contract: a model prediction over the case's input span goes through
 * `deidentify` with an injected pipeline. The prediction carries the package's
 * own input unit (UTF-16, converted with `scalarToUtf16Offset`). The returned
 * span must land on the case's grapheme-snapped scalar offsets, report them in
 * the contract's unit (Unicode scalars) and redact to the expected bytes.
 */
async function checkOffsetCase(item: OffsetCase): Promise<void> {
  const text = item.text;
  const start = scalarToUtf16Offset(text, item.input_start);
  const end = scalarToUtf16Offset(text, item.input_end);
  const pipeline: RawTokenClassificationPipeline = () => [
    { entity: "B-NAME", score: 0.99, index: 1, word: text.slice(start, end), start, end },
  ];
  const result = await deidentify(text, {
    pipeline,
    hashSecret: OFFSET_HASH_SECRET,
    docId: "contract-gate",
    replacement: () => item.replacement,
  });
  expectCase(result.spans.length === 1, "span_count_mismatch");
  const span = result.spans[0]!;
  const scalarStart = attempt(() => utf16ToScalarOffset(text, span.start), "offset_not_scalar_boundary");
  const scalarEnd = attempt(() => utf16ToScalarOffset(text, span.end), "offset_not_scalar_boundary");
  expectCase(
    scalarStart === item.expected_start && scalarEnd === item.expected_end,
    "grapheme_boundary_mismatch",
  );
  expectCase(
    span.start === item.expected_start && span.end === item.expected_end,
    "offset_unit_mismatch",
  );
  expectCase(sameUtf8(result.deidentifiedText, item.expected_redacted), "redaction_mismatch");
}

const offsetContract: FixtureChecker = () => ({ groups: { cases: checkOffsetCase } });

function expectKitRejection(error: unknown, reason: string, fieldPath?: string): void {
  expectCase(error instanceof KitParityError, "rejection_type_mismatch");
  expectCase(error.code === reason, "reason_mismatch");
  if (fieldPath !== undefined) {
    expectCase(error.fieldPath === fieldPath, "field_path_mismatch");
  }
}

const kitParityVectors: FixtureChecker = (document: KitParityVectors) => {
  const sentinel = document.profile.privacy_sentinel;
  const sample =
    document.vectors.find((vector) => vector.id === "emoji_sequences") ?? document.vectors[0];
  const converters = {
    scalar: scalarToUtf16Offset,
    utf8: utf8ToScalarOffset,
    utf16: utf16ToScalarOffset,
  };
  return {
    groups: {
      vectors: (vector: KitParityVectors["vectors"][number]) => {
        const result = webResult(vector);
        const actual = attempt(
          () => serializeKitParityResult(toKitParityResult(result)),
          "projection_rejected",
        );
        expectCase(actual === vector.result_json, "canonical_bytes_mismatch");
        expectCase(sha256(actual) === vector.result_sha256, "result_digest_mismatch");
        expectCase(
          sha256(vector.deidentified_text) === vector.deidentified_sha256,
          "deidentified_digest_mismatch",
        );
        expectCase(
          sameUtf8(spansToRedactedText(vector.text, result.spans), vector.deidentified_text),
          "redaction_mismatch",
        );
        const parsed = attempt(() => parseKitParityResult(vector.result_json), "parse_rejected");
        const fromBytes = attempt(
          () => parseKitParityResult(new TextEncoder().encode(vector.result_json)),
          "parse_rejected",
        );
        expectCase(
          serializeKitParityResult(parsed) === vector.result_json &&
            isDeepStrictEqual(parsed, fromBytes),
          "round_trip_mismatch",
        );
        attempt(() => verifyKitParityResult(parsed, vector.text), "verification_failed");
      },
      rejections: (record: KitParityVectors["rejections"][number]) => {
        const error = rejectionOf(() => parseKitParityResult(record.input));
        expectKitRejection(error, record.reason, record.field_path);
        expectCase(!(error as Error).message.includes(sentinel), "message_leaks_value");
      },
      source_rejections: (record: KitParityVectors["source_rejections"][number]) => {
        const parsed = attempt(() => parseKitParityResult(record.input), "parse_rejected");
        const error = rejectionOf(() => verifyKitParityResult(parsed, record.text));
        expectKitRejection(error, record.reason, record.field_path);
      },
      offset_rejections: (record: KitParityVectors["offset_rejections"][number]) => {
        const convert = Object.hasOwn(converters, record.unit) ? converters[record.unit] : undefined;
        expectCase(convert !== undefined, "offset_unit_unknown");
        expectKitRejection(rejectionOf(() => convert(record.text, record.offset)), record.reason);
      },
      compatibility: (record: KitParityVectors["compatibility"][number]) => {
        expectCase(sample !== undefined, "case_not_exercised");
        const bundle = {
          offsetContractVersion: record.offset_contract_version,
          decoderContractVersion: record.decoder_contract_version,
        };
        if (record.outcome === "accepted") {
          const accepted: KitParityResult = attempt(
            () => acceptKitParityResult(sample.result_json, bundle),
            "compatibility_mismatch",
          );
          expectCase(
            isDeepStrictEqual(accepted, parseKitParityResult(sample.result_json)),
            "compatibility_mismatch",
          );
          return;
        }
        const candidates = [sample.result_json, "not json", document.rejections[0]?.input ?? "{}"];
        for (const candidate of candidates) {
          expectKitRejection(
            rejectionOf(() => acceptKitParityResult(candidate, bundle)),
            record.outcome,
          );
        }
      },
    },
  };
};

function expectPolicyRejection(error: unknown, code: string, fieldPath: string): void {
  expectCase(error instanceof PortablePolicyError, "rejection_type_mismatch");
  expectCase(error.code === code, "reason_mismatch");
  expectCase(error.fieldPath === fieldPath, "field_path_mismatch");
}

const portablePolicyVectors: FixtureChecker = (document: PortablePolicyVectors) => ({
  groups: {
    decision_cases: (item: DecisionCase) => {
      const outcome = attempt(() => decide(document, item), "decision_rejected");
      const actual = serializeKitParityResult(outcome.result);
      expectCase(actual === item.expected.result_json, "canonical_bytes_mismatch");
      expectCase(sha256(actual) === item.expected.result_sha256, "result_digest_mismatch");
      expectCase(
        sameUtf8(outcome.result.deidentified_text, item.expected.deidentified_text),
        "redaction_mismatch",
      );
      expectCase(isDeepStrictEqual(outcome.decisions, item.expected.decisions), "decision_mismatch");
      expectCase(outcome.policyDigest === item.expected.policy_digest, "policy_digest_mismatch");
    },
    error_cases: (item: ErrorCase) => {
      const error = rejectionOf(() => decide(document, item));
      expectPolicyRejection(error, item.expected.code, item.expected.field_path);
      expectCase(
        item.text === "" || !(error as Error).message.includes(item.text),
        "message_leaks_value",
      );
    },
    load_cases: (item: LoadCase) => {
      if (item.expected.code !== undefined) {
        expectPolicyRejection(
          rejectionOf(() => runLoadCase(item)),
          item.expected.code,
          item.expected.field_path ?? "$",
        );
        return;
      }
      const policy = attempt(() => runLoadCase(item), "unexpected_rejection");
      expectCase(policy.name === item.expected.name, "policy_name_mismatch");
      expectCase(policy.digest === item.expected.digest, "policy_digest_mismatch");
      expectCase(
        isDeepStrictEqual([...policy.requiredCapabilities], item.expected.required_capabilities),
        "capabilities_mismatch",
      );
    },
  },
});

// The decision runtime returns results only to clinician mode with an
// acknowledged notice; the gate replays the vectors as that reviewer.
const reviewedDecision = {
  clinicianMode: true,
  acknowledgement: acknowledgeNotice(
    disclaimerForCapability("decisions"),
    new Date("2000-01-01T00:00:00Z"),
  ),
};

const decisionEncoder: FixtureChecker = (document: DecisionFixture) => {
  const tokenizer = new WordLevelTokenizer(document.tokenizer);
  return {
    groups: {
      cases: async (row: DecisionFixture["cases"][number]) => {
        const settings = Object.hasOwn(document.runtimes, row.runtime)
          ? document.runtimes[row.runtime]
          : undefined;
        expectCase(settings !== undefined, "runtime_settings_missing");
        const session = tinySession(document.encoder, settings.fault);
        const runtime = new EncoderDecisionRuntime({
          encoder: createOrtDecisionEncoder({ session, Tensor }),
          tokenizer,
          identity: document.backend,
          configuration: configuration(settings),
          ...(row.policy === null ? {} : { policy: row.policy }),
          ...(row.calibration_profiles === null
            ? {}
            : { calibrationProfiles: row.calibration_profiles }),
        });
        const result = await runtime.decide(JSON.stringify(row.request), reviewedDecision);
        expectCase(
          closeEnough(result, row.expected.result, document.tolerance.scores),
          "result_mismatch",
        );
        expectCase(
          result.autonomous_action === false && result.review.required === true,
          "review_contract_mismatch",
        );
        expectCase(
          session.calls.length === row.expected.encoder_calls.length,
          "encoder_call_count_mismatch",
        );
        row.expected.encoder_calls.forEach((call, index) => {
          const recorded = session.calls[index]!;
          expectCase(
            isDeepStrictEqual(recorded.ids, call.input_ids) && recorded.type === "int64",
            "encoder_input_mismatch",
          );
          if (call.logits !== null && recorded.logits !== null) {
            expectCase(
              closeEnough(recorded.logits, call.logits, document.tolerance.logits),
              "encoder_logits_mismatch",
            );
          }
        });
      },
      invalid_requests: (row: DecisionFixture["invalid_requests"][number]) => {
        const error = rejectionOf(() => parseDecisionRequest(JSON.stringify(row.request)));
        expectCase(error instanceof DecisionRuntimeError, "rejection_type_mismatch");
        expectCase(error.kind === row.error, "reason_mismatch");
      },
    },
  };
};

const tokenizerConformance: FixtureChecker = async (
  document: TokenizerVectors,
  context: CheckContext,
) => {
  const directory = posix.dirname(context.fixturePath);
  const text = async (path: string) =>
    new TextDecoder("utf-8", { fatal: true }).decode(await context.read(path));
  const support = JSON.parse(
    await text(posix.join(directory, "tokenizer_runtime_support_v1.json")),
  ) as RuntimeSupport;
  const assets = posix.join(directory, document.tokenizer.directory);
  const tokenizerBytes = await context.read(posix.join(assets, "tokenizer.json"));
  const tokenizerConfig = JSON.parse(
    await text(posix.join(assets, "tokenizer_config.json")),
  ) as Record<string, unknown>;
  const errors: string[] = [];
  if (sha256(tokenizerBytes) !== document.tokenizer.sha256) {
    errors.push("tokenizer_asset_digest_mismatch");
  }
  const Tokenizer = await loadTokenizerClass();
  const tokenizer = new Tokenizer(
    JSON.parse(new TextDecoder().decode(tokenizerBytes)),
    tokenizerConfig,
  );
  const report = verify(document, support, makeRunner(tokenizer));
  const byCase = new Map<string, string>();
  let everyCase: string | undefined;
  for (const mismatch of report.mismatches) {
    const code = mismatch.code.toLowerCase();
    if (mismatch.caseId !== "*") {
      if (!byCase.has(mismatch.caseId)) {
        byCase.set(mismatch.caseId, code);
      }
    } else if (mismatch.code === "TOKENIZER_DECLARED_DIVERGENCE_STALE") {
      errors.push(code);
    } else {
      everyCase ??= code;
    }
  }
  return {
    groups: {
      cases: (item: TokenizerVectors["cases"][number]) => {
        const code = everyCase ?? byCase.get(item.id);
        if (code !== undefined) {
          throw new ContractCaseFailure(code);
        }
      },
    },
    errors,
  };
};

interface CatalogFilterVectors {
  rows: { repo_id: string }[];
  cases: { id: string; query: Record<string, unknown>; expected_repo_ids: string[] }[];
  lookups: { repo_id: string; found: boolean }[];
}

/** Fixture query keys and the `openmed/catalog` filter fields they set. */
const CATALOG_QUERY_FIELDS: Readonly<Record<string, keyof ModelCatalogFilter>> = {
  format: "format",
  tier: "tier",
  max_param_count: "maxParamCount",
  language: "language",
  license: "license",
};

/**
 * catalog_filters_v1: the rows load through the `openmed/catalog` JSON Lines
 * parser, as the Android and Swift catalogs load them. Each query keeps the
 * expected repo ids in catalog order; each lookup matches repo ids exactly.
 */
const catalogFilters: FixtureChecker = (document: CatalogFilterVectors) => {
  const catalog = attempt(
    () => parseModelCatalogJsonl(document.rows.map((row) => JSON.stringify(row)).join("\n")),
    "catalog_rows_rejected",
  );
  expectCase(
    isDeepStrictEqual(
      catalog.entries.map((entry) => entry.repo_id),
      document.rows.map((row) => row.repo_id),
    ),
    "catalog_order_mismatch",
  );
  return {
    groups: {
      cases: (item: CatalogFilterVectors["cases"][number]) => {
        const filter: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(item.query)) {
          const field = Object.hasOwn(CATALOG_QUERY_FIELDS, key)
            ? CATALOG_QUERY_FIELDS[key]
            : undefined;
          expectCase(field !== undefined, "query_key_unknown");
          // A null query value sets no filter, as in the other runtimes.
          if (value !== null) {
            filter[field] = value;
          }
        }
        const rows = attempt(
          () => catalog.listModels(filter as ModelCatalogFilter),
          "filter_rejected",
        );
        expectCase(
          isDeepStrictEqual(
            rows.map((entry) => entry.repo_id),
            item.expected_repo_ids,
          ),
          "repo_ids_mismatch",
        );
      },
      lookups: (item: CatalogFilterVectors["lookups"][number]) => {
        const entry = catalog.getModel(item.repo_id);
        expectCase(
          item.found ? entry?.repo_id === item.repo_id : entry === undefined,
          "lookup_mismatch",
        );
      },
    },
  };
};

interface CrisisRoutingVectors {
  generic_notice: string;
  cases: { locale: string; matched: string | null; ids: string[] }[];
}

/**
 * crisis_routing_v1: a crisis signal in each case's locale returns the
 * mandatory generic notice, the case's matched locale and its resource ids
 * from the bundled table. Mirrors tests/web/test_crisis_routing.spec.ts.
 */
const crisisRouting: FixtureChecker = (document: CrisisRoutingVectors) => {
  const router = new CrisisRouting();
  return {
    groups: {
      cases: (row: CrisisRoutingVectors["cases"][number]) => {
        const notice = router.route(row.locale, true);
        expectCase(notice?.mandatory === true, "notice_missing");
        expectCase(notice.text === document.generic_notice, "notice_text_mismatch");
        expectCase(notice.matchedLocale === row.matched, "matched_locale_mismatch");
        expectCase(
          isDeepStrictEqual(
            notice.resources.map((resource) => resource.id),
            row.ids,
          ),
          "resource_ids_mismatch",
        );
      },
    },
  };
};

/**
 * date_shift_v1: every vector's recorded digest, then the web offset in every
 * input form a caller may use (secret text and bytes, patient key text and
 * bytes, seed text, bigint and number), at the vector's maxDays and at the
 * largest safe maxDays, and the ISO date shift in both directions.
 */
const dateShift: FixtureChecker = (document: DateShiftVectors) => {
  const expectOffsets = (offsets: number[], expected: number, reason: string) =>
    expectCase(offsets.length > 0 && offsets.every((offset) => offset === expected), reason);
  return {
    groups: {
      secrets: async (secret: Secret) => {
        expectCase(secret.test_only === true, "secret_not_test_only");
        if (secret.utf8 !== undefined) {
          expectCase(
            Buffer.compare(Buffer.from(secret.utf8, "utf8"), Buffer.from(secret.hex, "hex")) === 0,
            "secret_encoding_mismatch",
          );
        }
        const vectors = document.patient_key_offsets.filter(
          (vector) => vector.secret_id === secret.id,
        );
        expectCase(vectors.length > 0, "case_not_exercised");
        for (const vector of vectors) {
          const offsets = await attemptAsync(
            () => patientKeyOffsets(document, vector),
            "offset_rejected",
          );
          expectOffsets(offsets, vector.offset_days, "secret_form_mismatch");
        }
      },
      patient_key_offsets: async (vector: PatientVector) => {
        expectCase(
          attempt(() => patientKeyDigest(document, vector), "secret_unavailable") ===
            vector.digest_sha256_hex,
          "digest_mismatch",
        );
        const offsets = await attemptAsync(
          () => patientKeyOffsets(document, vector),
          "offset_rejected",
        );
        expectOffsets(offsets, vector.offset_days, "offset_mismatch");
        for (const maxDays of LARGE_MAX_DAYS) {
          const large = await attemptAsync(
            () => patientKeyOffsets(document, vector, maxDays),
            "offset_rejected",
          );
          expectOffsets(
            large,
            offsetFromDigest(vector.digest_sha256_hex, maxDays),
            "large_max_days_mismatch",
          );
        }
      },
      seed_offsets: async (vector: SeedVector) => {
        expectCase(
          seedDigest(document, vector.seed_decimal) === vector.digest_sha256_hex,
          "digest_mismatch",
        );
        const offsets = await attemptAsync(() => seedOffsets(vector), "offset_rejected");
        expectOffsets(offsets, vector.offset_days, "offset_mismatch");
        for (const maxDays of LARGE_MAX_DAYS) {
          const large = await attemptAsync(() => seedOffsets(vector, maxDays), "offset_rejected");
          expectOffsets(
            large,
            offsetFromDigest(vector.digest_sha256_hex, maxDays),
            "large_max_days_mismatch",
          );
        }
      },
      date_shifts: async (vector: DateVector) => {
        const offset = await attemptAsync(
          () => dateVectorOffset(document, vector),
          "offset_rejected",
        );
        expectCase(offset === vector.offset_days, "offset_mismatch");
        expectCase(
          attempt(() => shiftIsoDate(vector.source_date, offset), "date_rejected") ===
            vector.shifted_date,
          "shifted_date_mismatch",
        );
        expectCase(
          attempt(() => shiftIsoDate(vector.shifted_date, -vector.offset_days), "date_rejected") ===
            vector.source_date,
          "reverse_shift_mismatch",
        );
      },
    },
  };
};

/**
 * error_codes_v1: every registry code is a web code with the same retryable
 * flag. A scenario whose `web` cell is `required` runs each web trigger with
 * the scenario's inputs and must throw an OpenMedError with its code; any
 * other cell must give its reason and have no trigger.
 */
const errorCodes: FixtureChecker = (document: ErrorCodeVectors) => {
  const webCodes = Object.values(OPENMED_ERROR_CODES) as string[];
  const fixtureCodes = new Set(document.codes.map((item) => item.code));
  return {
    groups: {
      codes: (item: CodeEntry) => {
        expectCase(webCodes.includes(item.code), "code_unknown");
        expectCase(
          OPENMED_ERROR_CODE_RETRYABLE[item.code as OpenMedErrorCode] === item.retryable,
          "retryable_mismatch",
        );
      },
      scenarios: async (scenario: Scenario) => {
        const cell = scenario.runtimes.web;
        expectCase(cell !== undefined, "runtime_cell_missing");
        const triggers = Object.hasOwn(WEB_TRIGGERS, scenario.id)
          ? WEB_TRIGGERS[scenario.id]
          : undefined;
        if (cell.status !== "required") {
          expectCase(typeof cell.reason === "string" && cell.reason.length > 0, "cell_reason_missing");
          expectCase(triggers === undefined, "trigger_not_required");
          return;
        }
        expectCase(triggers !== undefined && triggers.length > 0, "trigger_missing");
        for (const trigger of triggers) {
          const error = await asyncRejectionOf(() => trigger(scenario.inputs));
          expectCase(error instanceof OpenMedError, "rejection_type_mismatch");
          expectCase(
            error.errorCode === scenario.code && openMedErrorCode(error) === scenario.code,
            "error_code_mismatch",
          );
          expectCase(
            error.retryable === OPENMED_ERROR_CODE_RETRYABLE[scenario.code],
            "retryable_mismatch",
          );
          for (const value of inputValues(scenario.inputs)) {
            expectCase(
              !error.message.includes(value) && !String(error).includes(value),
              "message_leaks_value",
            );
          }
        }
      },
    },
    // A web code the registry vectors do not list is a fixture-level gap.
    errors: webCodes.some((code) => !fixtureCodes.has(code)) ? ["code_not_in_fixture"] : [],
  };
};

/**
 * identifier_validators_v1: every valid value of a case passes, and every
 * invalid value fails, both the `IDENTIFIER_VALIDATORS` entry and the named
 * export of the `openmed/validators` subpath.
 */
const identifierValidators: FixtureChecker = (document: IdentifierVectors) => {
  const references = new Set(document.cases.map((item) => referenceName(item.reference)));
  return {
    groups: {
      cases: (item: IdentifierCase) => {
        const checks = webValidators(item);
        expectCase(checks !== undefined, "validator_missing");
        const { checked, mismatches } = validatorMismatches(item, checks);
        expectCase(checked > 0, "case_not_exercised");
        expectCase(!mismatches.some((mismatch) => mismatch.expected), "valid_value_rejected");
        expectCase(mismatches.length === 0, "invalid_value_accepted");
      },
    },
    // A web validator with no shared vector is a fixture-level gap.
    errors: Object.keys(IDENTIFIER_VALIDATORS).some((name) => !references.has(name))
      ? ["validator_not_in_fixture"]
      : [],
  };
};

/**
 * receipt_verification_v1: each report is taken from the fixture text as the
 * generator wrote it, since its float literals are part of the signed bytes.
 * The web payloads must match the candidates byte for byte, and the verdict
 * must be the case's, for text, bytes, canonical text and a byte key alike.
 */
const receiptVerification: FixtureChecker = async (
  document: ReceiptVectors,
  context: CheckContext,
) => {
  const text = new TextDecoder("utf-8", { fatal: true }).decode(
    await context.read(context.fixturePath),
  );
  const reports = attempt(() => reportTexts(text, document), "report_text_unreadable");
  return {
    groups: {
      cases: async (item: ReceiptCase, index: number) => {
        const raw = reports[index]?.raw;
        expectCase(
          raw !== undefined && isDeepStrictEqual(JSON.parse(raw), item.report),
          "report_text_mismatch",
        );
        const reason = Object.hasOwn(EXPECTED_REASONS, item.id) ? EXPECTED_REASONS[item.id] : undefined;
        expectCase(reason !== undefined, "expected_reason_missing");
        const key = attempt(() => keyMaterial(document, item), "test_key_missing");
        const payloads = attempt(() => auditReportPayloads(raw), "payloads_rejected");
        expectCase(
          isDeepStrictEqual(
            payloads.map((payload) => payload.spanOrder),
            item.candidates.map((candidate) => candidate.span_order),
          ),
          "span_order_mismatch",
        );
        payloads.forEach((payload, position) => {
          const candidate = item.candidates[position]!;
          expectCase(
            Buffer.compare(
              Buffer.from(payload.repro),
              Buffer.from(candidate.repro_payload_b64, "base64"),
            ) === 0,
            "repro_payload_mismatch",
          );
          expectCase(
            Buffer.compare(
              Buffer.from(payload.signing),
              Buffer.from(candidate.signing_payload_b64, "base64"),
            ) === 0,
            "signing_payload_mismatch",
          );
          expectCase(
            `sha256:${sha256(payload.repro)}` === candidate.expected_repro_hash,
            "repro_hash_mismatch",
          );
          expectCase(
            createHmac("sha256", key).update(payload.signing).digest("hex") ===
              candidate.expected_hmac,
            "hmac_mismatch",
          );
        });
        expectCase(
          payloads.some((payload) => `sha256:${sha256(payload.repro)}` === item.report.repro_hash) ===
            item.expected.repro_hash_matches,
          "repro_hash_match_mismatch",
        );
        const expected = {
          result: item.expected.verifies,
          reason,
          spanOrder: item.expected.matched_span_order,
        };
        const canonical = attempt(() => canonicalAuditJson(raw), "canonical_json_rejected");
        const forms: [string | Uint8Array, string | Uint8Array][] = [
          [raw, key],
          [new TextEncoder().encode(raw), key],
          [canonical, key],
          [raw, new TextEncoder().encode(key)],
        ];
        for (const [report, secret] of forms) {
          const outcome = await attemptAsync(
            () => verifyAuditReport(report, secret),
            "verifier_rejected",
          );
          expectCase(isDeepStrictEqual(outcome, expected), "verdict_mismatch");
        }
        // Negative control: the wrong key never verifies.
        const wrong = await attemptAsync(
          () => verifyAuditReport(raw, `${key}!`),
          "verifier_rejected",
        );
        expectCase(
          wrong.result === false &&
            (!item.expected.verifies || wrong.reason === "signature_mismatch"),
          "wrong_key_verdict_mismatch",
        );
      },
    },
  };
};

interface SafetyPrimitiveVectors {
  acknowledged_at: string;
}

/**
 * safety_primitives_v1: each tier resolves to its notice and obligations,
 * each bundled notice equals the Python catalog entry and acknowledges with
 * the case's receipt, and every capability and entry-point alias resolves to
 * its notice. Mirrors tests/web/test_disclaimer.spec.ts.
 */
const safetyPrimitives: FixtureChecker = (document: SafetyPrimitiveVectors) => {
  const instant = new Date(document.acknowledged_at);
  const aliases = (map: Record<string, string>) => {
    for (const [capability, id] of Object.entries(map)) {
      expectCase(disclaimerForCapability(capability).id === id, "capability_notice_mismatch");
    }
  };
  return {
    groups: {
      tiers: (row) => {
        expectCase(disclaimerForTier(row.tier).id === row.notice_id, "tier_notice_mismatch");
        expectCase(
          isDeepStrictEqual([...regulatoryObligations(row.tier)].sort(), row.obligations),
          "obligations_mismatch",
        );
      },
      notices: (row) => {
        const notice = disclaimerById(row.id);
        expectCase(notice !== undefined, "notice_missing");
        const { acknowledgement, ...expected } = row;
        expectCase(isDeepStrictEqual(notice, expected), "notice_mismatch");
        expectCase(
          isDeepStrictEqual(acknowledgeNotice(notice, instant), acknowledgement),
          "acknowledgement_mismatch",
        );
        expectCase(Object.isFrozen(notice), "notice_not_frozen");
      },
      capability_notices: aliases,
      entry_point_overrides: aliases,
    },
  };
};

/**
 * sdk_config_v1: a valid document parses to its resolved form, in field
 * order, frozen and stable under a second parse; an invalid one fails with
 * exactly the case's ordered issues and a value-free message.
 */
const sdkConfig: FixtureChecker = () => ({
  groups: {
    valid: (item: SdkValidCase) => {
      expectCase(isDeepStrictEqual(validateSdkConfig(item.config), []), "issues_mismatch");
      const config = attempt(() => parseSdkConfig(item.config), "unexpected_rejection");
      expectCase(isDeepStrictEqual({ ...config }, item.resolved), "resolved_mismatch");
      expectCase(
        isDeepStrictEqual(Object.keys(config), [...SDK_CONFIG_FIELDS]),
        "field_order_mismatch",
      );
      expectCase(Object.isFrozen(config), "config_not_frozen");
      const again = attempt(
        () => parseSdkConfig(JSON.parse(JSON.stringify(config))),
        "round_trip_mismatch",
      );
      expectCase(isDeepStrictEqual(again, config), "round_trip_mismatch");
      expectCase(
        attempt(() => loadPortablePolicy(config.policy_profile), "policy_profile_rejected").name ===
          config.policy_profile,
        "policy_profile_mismatch",
      );
    },
    invalid: (item: SdkInvalidCase) => {
      expectCase(
        isDeepStrictEqual(validateSdkConfig(item.config), item.errors),
        "issues_mismatch",
      );
      const error = rejectionOf(() => parseSdkConfig(item.config));
      expectCase(error instanceof SdkConfigError, "rejection_type_mismatch");
      expectCase(error.code === "sdk_config_invalid", "reason_mismatch");
      expectCase(isDeepStrictEqual(error.issues, item.errors), "issues_mismatch");
      expectCase(Object.isFrozen(error.issues), "issues_not_frozen");
      for (const value of messageLeakCandidates(item.config)) {
        expectCase(!error.message.includes(value), "message_leaks_value");
      }
    },
  },
});

/** The web package's checker for each web-required contract-gate fixture. */
export const WEB_CONTRACT_CHECKERS: Readonly<Record<string, FixtureChecker>> = Object.freeze({
  catalog_filters_v1: catalogFilters,
  crisis_routing_v1: crisisRouting,
  date_shift_v1: dateShift,
  decision_encoder_v1: decisionEncoder,
  error_codes_v1: errorCodes,
  identifier_validators_v1: identifierValidators,
  kit_parity_vectors: kitParityVectors,
  offset_contract: offsetContract,
  portable_policy_vectors: portablePolicyVectors,
  receipt_verification_v1: receiptVerification,
  safety_primitives_v1: safetyPrimitives,
  sdk_config_v1: sdkConfig,
  tokenizer_conformance_v1: tokenizerConformance,
});
