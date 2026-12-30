// Shared helpers for tests/fixtures/parity/sdk_config_v1.json: the fixture's
// types and the configuration values an error message must never echo. Used
// by test_sdk_config.spec.ts and the contract-gate reporter.
import {
  SDK_CONFIG_FIELDS,
  SDK_CONFIG_ISSUE_CODES,
  type SdkConfigIssue,
} from "../../js/openmedkit-web/src/index";

export interface ValidCase {
  id: string;
  config: unknown;
  resolved: Record<string, unknown>;
}

export interface InvalidCase {
  id: string;
  config: unknown;
  errors: SdkConfigIssue[];
}

export interface Vectors {
  schema: string;
  version: number;
  synthetic: boolean;
  sdk_config_schema: string;
  sdk_config_version: number;
  fields: string[];
  defaults: Record<string, unknown>;
  issue_codes: string[];
  valid: ValidCase[];
  invalid: InvalidCase[];
}

/**
 * Keys and values of a configuration that an error message must not contain.
 * Messages may name codes and known fields only, so those are left out, as are
 * strings too short to identify a value.
 */
export function messageLeakCandidates(config: unknown): string[] {
  const values =
    config !== null && typeof config === "object"
      ? Object.entries(config).flatMap(([key, value]) => [key, String(value)])
      : [String(config)];
  return values.filter(
    (value) =>
      value.length >= 3 &&
      !(SDK_CONFIG_FIELDS as readonly string[]).includes(value) &&
      !(SDK_CONFIG_ISSUE_CODES as readonly string[]).includes(value),
  );
}
