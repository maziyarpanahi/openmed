// Compile-time checks that the hand-written public types match the generated
// contract types. Nothing imports this module, so packages that compile the
// web sources with `noUnusedLocals` (the browser extension) never see these
// unused aliases, while `npm run typecheck` here still checks them.
import type { OpenMedContractSpan } from "./generated/contract-types";
import type { EvidenceRef, OpenMedSpan } from "./types";

/** `true` when `A` and `B` are assignable to each other. */
type MutuallyAssignable<A, B> = [A] extends [B]
  ? [B] extends [A]
    ? true
    : false
  : false;
type AssertTrue<T extends true> = T;

/**
 * Fields the generated span type still describes at schema version 1: the
 * contract types are generated from the frozen `span_v1.schema.json` until
 * the native kits adopt typed evidence (`PINNED_SCHEMA_FILES` in
 * `scripts/codegen/contract_schema.py`). Drop this exclusion with the pin.
 */
type PinnedSpanFields = "schema_version" | "evidence";

/**
 * Fails `npm run typecheck` when the hand-written `OpenMedSpan` and the
 * generated `span.schema.json` type diverge.
 */
export type OpenMedSpanMatchesContract = AssertTrue<
  MutuallyAssignable<
    Omit<OpenMedSpan, PinnedSpanFields>,
    Omit<OpenMedContractSpan, PinnedSpanFields>
  >
>;

/** Fails `npm run typecheck` if span evidence stops being a locator list. */
export type OpenMedSpanEvidenceIsLocatorList = AssertTrue<
  MutuallyAssignable<OpenMedSpan["evidence"], EvidenceRef[]>
>;
