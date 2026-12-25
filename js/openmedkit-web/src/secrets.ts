/**
 * Local detection of provider tokens and private-key blocks.
 *
 * A port of `_TOKEN_PATTERNS`, `_private_key_candidates` and
 * `_select_candidates` in `openmed.core.secrets`. Authorization headers and
 * `NAME=value` assignments, which the Python detector also reports, are not
 * covered here. Nothing in this module performs I/O or logs.
 */

export type SecretTokenCategory = "access_key" | "access_token" | "api_key" | "private_key";

/** A finding without the matched value. */
export interface SecretTokenFinding {
  category: SecretTokenCategory;
  /** Inclusive start, in UTF-16 code units. */
  start: number;
  /** Exclusive end, in UTF-16 code units. */
  end: number;
}

interface Candidate extends SecretTokenFinding {
  priority: number;
}

// The Python detector drops longer values, which only a JWT can reach.
const MAX_TOKEN_LENGTH = 4096;

function tokenPattern(
  body: string,
  category: SecretTokenCategory,
  priority: number,
): { pattern: RegExp; category: SecretTokenCategory; priority: number } {
  return {
    pattern: new RegExp(`(?<![A-Za-z0-9_])${body}(?![A-Za-z0-9_])`, "g"),
    category,
    priority,
  };
}

const TOKEN_PATTERNS = /* @__PURE__ */ [
  tokenPattern("github_pat_[A-Za-z0-9_]{20,255}", "access_token", 80),
  tokenPattern("gh[pousr]_[A-Za-z0-9]{20,255}", "access_token", 80),
  tokenPattern("xox[baprs]-[A-Za-z0-9-]{10,255}", "access_token", 80),
  tokenPattern("xapp-[A-Za-z0-9-]{10,255}", "access_token", 80),
  tokenPattern("hf_[A-Za-z0-9]{20,255}", "access_token", 80),
  tokenPattern("ya29\\.[A-Za-z0-9_-]{20,255}", "access_token", 80),
  // The optional group consumes an incomplete JWT too, so a long run holding
  // many "eyJ" is scanned once and not again from each of them.
  tokenPattern(
    "eyJ[A-Za-z0-9_-]{8,}(\\.[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{8,})?",
    "access_token",
    82,
  ),
  tokenPattern("AKIA[0-9A-Z]{16}", "access_key", 84),
  tokenPattern("ASIA[0-9A-Z]{16}", "access_key", 84),
  tokenPattern("AIza[0-9A-Za-z_-]{30,40}", "api_key", 82),
  tokenPattern("(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,255}", "api_key", 82),
  tokenPattern("sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,255}", "api_key", 82),
  tokenPattern("npm_[A-Za-z0-9]{20,255}", "api_key", 80),
  tokenPattern("pypi-[A-Za-z0-9_-]{20,255}", "api_key", 80),
];

const PRIVATE_KEY_BOUNDARY =
  /-----(BEGIN|END) ((?:(?:RSA|EC|DSA|OPENSSH|ENCRYPTED) )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----/g;

function privateKeyCandidates(text: string): Candidate[] {
  const candidates: Candidate[] = [];
  const firstBegin = new Map<string, number>();
  for (const match of text.matchAll(PRIVATE_KEY_BOUNDARY)) {
    const kind = match[2]!;
    const begin = firstBegin.get(kind);
    if (match[1] === "BEGIN") {
      if (begin === undefined) firstBegin.set(kind, match.index);
    } else if (begin !== undefined) {
      const end = match.index + match[0].length;
      candidates.push({ category: "private_key", start: begin, end, priority: 100 });
      firstBegin.delete(kind);
    }
  }
  // Without an END marker the key may run on, so cover everything after BEGIN.
  for (const start of firstBegin.values()) {
    candidates.push({ category: "private_key", start, end: text.length, priority: 99 });
  }
  return candidates;
}

/** The first index in `findings`, sorted by `start`, that begins at or after `start`. */
function insertionIndex(findings: readonly SecretTokenFinding[], start: number): number {
  let low = 0;
  let high = findings.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (findings[middle]!.start < start) low = middle + 1;
    else high = middle;
  }
  return low;
}

/**
 * Find provider tokens and private-key blocks in `text`.
 *
 * Findings are sorted by `start` and never overlap. `start` and `end` count
 * UTF-16 code units, so `text.slice(start, end)` is the detected value; the
 * Python detector counts code points, which differ after an emoji or another
 * character outside the Basic Multilingual Plane.
 *
 * @throws {TypeError} If `text` is not a string. The message does not contain
 * the value.
 */
export function detectSecretTokens(text: string): SecretTokenFinding[] {
  if (typeof text !== "string") throw new TypeError("text must be a string");

  const candidates = privateKeyCandidates(text);
  for (const { pattern, category, priority } of TOKEN_PATTERNS) {
    for (const match of text.matchAll(pattern)) {
      if (match.length > 1 && match[1] === undefined) continue;
      const start = match.index;
      const end = start + match[0].length;
      if (end - start <= MAX_TOKEN_LENGTH) candidates.push({ category, start, end, priority });
    }
  }

  candidates.sort((a, b) => b.priority - a.priority || a.start - b.start || b.end - a.end);
  const selected: SecretTokenFinding[] = [];
  for (const { category, start, end } of candidates) {
    const index = insertionIndex(selected, start);
    const overlapsPrevious = index > 0 && selected[index - 1]!.end > start;
    const overlapsNext = index < selected.length && selected[index]!.start < end;
    if (!overlapsPrevious && !overlapsNext) selected.splice(index, 0, { category, start, end });
  }
  return selected;
}
