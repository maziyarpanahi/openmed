// Ported from OpenMed under Apache-2.0 on 2026-12-01.
// https://github.com/maziyarpanahi/openmed/blob/337ae15b22a7a15f4114befe3824e7a837d5d972/openmed/core/decoding/spans.py
// The Web port maps native UTF-16 positions to scalar boundaries, tracks regional
// indicators in one pass and consumes nested ideographic descriptions iteratively.
type BreakClass =
  | "CR" | "LF" | "Control" | "Extend" | "ZWJ" | "SpacingMark" | "Prepend"
  | "L" | "V" | "T" | "LV" | "LVT" | "RegionalIndicator" | "Pictographic" | "Other";

const CONSONANT = /[\u0915-\u0939\u0958-\u095f\u0978-\u097f\u0995-\u09b9\u09dc-\u09df\u09f0-\u09f1\u0a15-\u0a39\u0a59-\u0a5e\u0a95-\u0ab9\u0b15-\u0b39\u0b5c-\u0b5d\u0b5f\u0b95-\u0bb9\u0c15-\u0c39\u0c58-\u0c5a\u0c95-\u0cb9\u0cdc-\u0cde\u0d15-\u0d3a]/u;
const LINKER = /[\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d]/u;
const PREPEND = /[\u0600-\u0605\u06dd\u070f\u0890-\u0891\u08e2\u0d4e\u{110bd}\u{110cd}\u{111c2}-\u{111c3}\u{1193f}\u{11941}\u{11a3a}\u{11a84}-\u{11a89}\u{11d46}\u{11f02}]/u;
const IDS_OPERATOR = /[\u2ff0-\u2fff\u31ef]/u;

function breakClass(point: string): BreakClass {
  if (point === "\r") return "CR";
  if (point === "\n") return "LF";
  if (point <= "\x7f") return point < " " || point === "\x7f" ? "Control" : "Other";
  if (point === "\u200d") return "ZWJ";
  if (/[\u1100-\u115f\ua960-\ua97c]/u.test(point)) return "L";
  if (/[\u1160-\u11a7\ud7b0-\ud7c6]/u.test(point)) return "V";
  if (/[\u11a8-\u11ff\ud7cb-\ud7fb]/u.test(point)) return "T";
  if (/[\uac00-\ud7a3]/u.test(point)) return (point.charCodeAt(0) - 0xac00) % 28 === 0 ? "LV" : "LVT";
  if (/[\u{1f1e6}-\u{1f1ff}]/u.test(point)) return "RegionalIndicator";
  if (PREPEND.test(point)) return "Prepend";
  if (/[\p{Mn}\p{Me}\u200c\u{1f3fb}-\u{1f3ff}\u{e0020}-\u{e007f}]/u.test(point)) return "Extend";
  if (/\p{Mc}/u.test(point)) return "SpacingMark";
  if (/[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/u.test(point)) return "Control";
  if (/[\u{1f000}-\u{1faff}\u2300-\u23ff\u2600-\u27bf]/u.test(point)) return "Pictographic";
  return "Other";
}

function attaches(kind: BreakClass): boolean {
  return kind === "Extend" || kind === "SpacingMark" || kind === "ZWJ";
}

function control(kind: BreakClass): boolean {
  return kind === "CR" || kind === "LF" || kind === "Control";
}

function hasBreak(points: string[], classes: BreakClass[], at: number, precedingIndicators: number): boolean {
  const previous = classes[at - 1]!;
  const current = classes[at]!;
  if (previous === "CR" && current === "LF") return false;
  if (control(previous) || control(current)) return true;
  if (previous === "L" && (current === "L" || current === "V" || current === "LV" || current === "LVT")) return false;
  if ((previous === "LV" || previous === "V") && (current === "V" || current === "T")) return false;
  if ((previous === "LVT" || previous === "T") && current === "T") return false;
  if (attaches(current) || previous === "Prepend") return false;
  if (CONSONANT.test(points[at]!)) {
    let linker = false;
    let i = at - 1;
    while (i >= 0 && attaches(classes[i]!)) {
      if (LINKER.test(points[i]!)) linker = true;
      i--;
    }
    if (linker && i >= 0 && CONSONANT.test(points[i]!)) return false;
  }
  if (current === "Pictographic" && previous === "ZWJ") {
    let i = at - 2;
    while (i >= 0 && classes[i] === "Extend") i--;
    if (classes[i] === "Pictographic") return false;
  }
  if (previous === "RegionalIndicator" && current === "RegionalIndicator") return precedingIndicators % 2 === 0;
  return true;
}

// Resolve nested ideographic descriptions right to left. Each operator consumes
// complete operands; an incomplete outer operator does not suppress a valid inner one.
function descriptionEnds(points: string[], classes: BreakClass[]): Map<number, number> {
  const ends = new Map<number, number>();
  const component = new Uint32Array(points.length + 1);
  for (let i = points.length - 1; i >= 0; i--) {
    const point = points[i]!;
    if (IDS_OPERATOR.test(point)) {
      let arity = 2;
      if (point === "\u2ffe" || point === "\u2fff") arity = 1;
      if (point === "\u2ff2" || point === "\u2ff3") arity = 3;
      let end = i + 1;
      for (let n = 0; n < arity && end > 0; n++) end = component[end]!;
      if (end > 0) ends.set(i, end);
      component[i] = end;
    } else if (!attaches(classes[i]!) && !control(classes[i]!) && !/\p{White_Space}/u.test(point)) {
      let end = i + 1;
      while (end < points.length && attaches(classes[end]!)) end++;
      component[i] = end;
    }
  }
  return ends;
}

function isWhitespaceCluster(points: string[], classes: BreakClass[], start: number, end: number): boolean {
  let space = false;
  for (let i = start; i < end; i++) {
    // Python str.isspace() includes the ASCII information separators.
    if (/[\p{White_Space}\u001c-\u001f]/u.test(points[i]!)) space = true;
    else if (classes[i] !== "Extend" && classes[i] !== "ZWJ") return false;
  }
  return space;
}

// Index native token offsets once. Interior UTF-16 offsets (including the
// midpoint of a surrogate pair) expand to their enclosing scalar boundaries.
export function graphemeOffsets(text: string) {
  const points = Array.from(text);
  const classes = points.map(breakClass);
  const descriptions = IDS_OPERATOR.test(text) ? descriptionEnds(points, classes) : undefined;
  const floor = new Uint32Array(text.length + 1);
  const ceil = new Uint32Array(text.length + 1);
  const units = new Uint32Array(points.length + 1);
  let clusterUnit = 0;
  let clusterScalar = 0;
  let unit = 0;
  let descriptionEnd = 0;
  let precedingIndicators = 0;
  for (let i = 0; i <= points.length; i++) {
    units[i] = unit;
    const end = i === points.length;
    if (end || (i > 0 && i >= descriptionEnd && hasBreak(points, classes, i, precedingIndicators))) {
      floor.fill(clusterScalar, clusterUnit, unit);
      ceil.fill(i, clusterUnit + 1, unit + 1);
      clusterUnit = unit;
      clusterScalar = i;
    }
    if (!end) {
      descriptionEnd = Math.max(descriptionEnd, descriptions?.get(i) ?? 0);
      precedingIndicators = classes[i] === "RegionalIndicator" ? precedingIndicators + 1 : 0;
      unit += points[i]!.length;
    }
  }
  floor[text.length] = points.length;

  // Refinement operates on native slices. Snap first, then trim whole clusters;
  // a space followed by a spacing mark is a meaningful cluster in the reference.
  function trimNative(start: number, end: number): { start: number; end: number } {
    const left = Math.max(0, Math.min(start, text.length));
    const right = Math.max(left, Math.min(end, text.length));
    let from = floor[left]!;
    let to = left === right ? from : ceil[right]!;
    while (from < to) {
      const next = ceil[units[from]! + 1]!;
      if (!isWhitespaceCluster(points, classes, from, next)) break;
      from = next;
    }
    while (to > from) {
      const previous = floor[units[to]! - 1]!;
      if (!isWhitespaceCluster(points, classes, previous, to)) break;
      to = previous;
    }
    return { start: units[from]!, end: units[to]! };
  }
  return { floor, ceil, points, trimNative };
}
