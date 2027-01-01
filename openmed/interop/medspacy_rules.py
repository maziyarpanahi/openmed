"""Read local medspaCy ConText JSON without loading a pipeline or callbacks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from openmed.clinical.lexicons.context_cues import ClinicalCueLexicon

_CATEGORIES = {
    "NEGATED_EXISTENCE": "negation",
    "POSSIBLE_EXISTENCE": "uncertainty",
    "UNCERTAINTY": "uncertainty",
    "HISTORICAL": "historical",
    "HYPOTHETICAL": "hypothetical",
    "RECENT": "recent",
}


def load_medspacy_rules(
    path: str | Path, *, language: str = "en", token_boundaries: bool = True
) -> tuple[ClinicalCueLexicon, dict[str, int]]:
    """Return an unregistered cue pack and counts of skipped rules by reason.

    Accept a medspaCy context_rules object or a bare rule array. Loss counts
    can overlap when a rule has multiple unsupported features. No caller-supplied values enter the report.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        raise ValueError("Cannot read ConText JSON") from None
    rules = payload.get("context_rules") if isinstance(payload, dict) else payload
    if not isinstance(rules, list):
        raise ValueError("Expected a ConText rule list")

    cues: dict[str, dict[str, None]] = defaultdict(dict)
    losses: Counter[str] = Counter()
    for rule in rules:
        if not isinstance(rule, dict):
            losses["invalid_rule"] += 1
            continue
        category = rule.get("category")
        reasons = []
        if isinstance(category, str) and category.strip().upper() in {
            "FAMILY",
            "FAMILY_HISTORY",
            "EXPERIENCER",
        }:
            reasons.append("family")
        if rule.get("pattern") is not None:
            reasons.append("pattern")
        if any(rule.get(key) is not None for key in ("on_match", "callback")):
            reasons.append("callback")
        if any(
            rule.get(key) is not None
            for key in ("allowed_types", "excluded_types", "max_targets", "max_scope")
        ):
            reasons.append("restricted_scope")
        if reasons:
            losses.update(reasons)
            continue
        literal = rule.get("literal")
        direction = rule.get("direction", "BIDIRECTIONAL")
        if not all(
            isinstance(v, str) and v.strip() for v in (literal, category, direction)
        ):
            losses["invalid_rule"] += 1
            continue
        category = category.strip().upper()
        direction = direction.strip().upper()
        literal = literal.strip()
        if direction == "PSEUDO":
            field = "pseudo_negation"
        elif direction == "TERMINATE":
            field = "scope_terminators"
        elif category not in _CATEGORIES:
            losses["unknown_category"] += 1
            continue
        elif direction not in {"FORWARD", "BACKWARD", "BIDIRECTIONAL"}:
            losses["unknown_direction"] += 1
            continue
        else:
            field = _CATEGORIES[category]
            if direction in {"BACKWARD", "BIDIRECTIONAL"}:
                cues["backward"][literal] = None
        cues[field][literal] = None

    pack = ClinicalCueLexicon(
        language=language,
        negation=tuple(cues["negation"]),
        pseudo_negation=tuple(cues["pseudo_negation"]),
        historical=tuple(cues["historical"]),
        hypothetical=tuple(cues["hypothetical"]),
        recent=tuple(cues["recent"]),
        uncertainty=tuple(cues["uncertainty"]),
        backward=tuple(cues["backward"]),
        scope_terminators=tuple(cues["scope_terminators"]),
        conjunction_terminators=(),
        token_boundaries=token_boundaries,
    )
    return pack, dict(losses)
