"""Fail-closed release gates for generative capabilities.

The gates read grounded-generation envelopes
(:mod:`openmed.clinical.grounded_generation`) and caller-supplied local
evaluation evidence, and return :class:`~openmed.eval.release_gates.GateCheck`
objects whose details carry only counts, rates, controlled codes and
thresholds. No source text, claim text or identifier is read from or written
to a report. Missing evidence fails a gate instead of manufacturing a pass.

Citation fidelity (:func:`evaluate_citation_fidelity`) has two checks:

* ``citation_span_integrity``: every envelope parses, belongs to the gated
  capability, and every cited span lies inside, and when source texts are
  supplied hashes to, its own source.
* ``citation_support``: clinician adjudications cover every released
  citation, no citation is adjudicated as contradicting its claim, and the
  claim support rate and citation precision meet the thresholds for the
  capability's regulatory tier.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

from openmed.clinical.grounded_generation import (
    GroundedGeneration,
    GroundedGenerationError,
    GroundingSource,
    text_span_evidence,
)
from openmed.core.intended_use import (
    IntendedUseError,
    RegulatoryTier,
    load_intended_use_registry,
)
from openmed.eval.citation_support_metrics import (
    ADJUDICATION_CONTRADICTS,
    ADJUDICATION_IRRELEVANT,
    ADJUDICATION_LABELS,
    ADJUDICATION_SUPPORTS,
    ADJUDICATION_UNCLEAR,
    CitationSupportError,
    ClinicianAdjudication,
)
from openmed.eval.release_gates import GateCheck

CITATION_SPAN_INTEGRITY_GATE: Final = "citation_span_integrity"
CITATION_SUPPORT_GATE: Final = "citation_support"

SPAN_INTEGRITY_REASONS: Final = (
    "capability_mismatch",
    "envelope_invalid",
    "reference_foreign_source",
    "reference_kind_mismatch",
    "reference_mismatch",
    "reference_out_of_bounds",
    "source_missing",
)
"""Closed set of span-integrity failure codes, counted per envelope."""

_SPAN_CODES: Final = frozenset(
    {
        "reference_foreign_source",
        "reference_kind_mismatch",
        "reference_mismatch",
        "reference_out_of_bounds",
    }
)
_TIER_ORDER: Final = tuple(RegulatoryTier)


@dataclass(frozen=True, slots=True)
class CitationFidelityThresholds:
    """Minimum citation fidelity for one regulatory tier.

    Attributes:
        claim_support_min: Minimum share of released claims with at least one
            citation adjudicated as ``supports``.
        citation_precision_min: Minimum share of adjudicated citations
            labelled ``supports``.
        adjudication_coverage_min: Minimum share of released citations with
            an adjudication. Every tier requires full coverage.
        contradicting_citation_max: Maximum citations adjudicated as
            ``contradicts``. Every tier allows none.
    """

    claim_support_min: float
    citation_precision_min: float
    adjudication_coverage_min: float = 1.0
    contradicting_citation_max: int = 0

    def to_dict(self) -> dict[str, float | int]:
        """Return the thresholds as plain numbers."""

        return {
            "claim_support_min": self.claim_support_min,
            "citation_precision_min": self.citation_precision_min,
            "adjudication_coverage_min": self.adjudication_coverage_min,
            "contradicting_citation_max": self.contradicting_citation_max,
        }


CITATION_FIDELITY_THRESHOLDS: Final = MappingProxyType(
    {
        RegulatoryTier.NON_CLINICAL: CitationFidelityThresholds(0.90, 0.85),
        RegulatoryTier.INFORMATIONAL: CitationFidelityThresholds(0.95, 0.90),
        RegulatoryTier.ASSISTIVE_REVIEW: CitationFidelityThresholds(0.95, 0.90),
        RegulatoryTier.RESTRICTED: CitationFidelityThresholds(0.98, 0.95),
    }
)
"""Default citation-fidelity thresholds by regulatory tier.

Callers may tighten them through ``thresholds``; a looser value fails the
support check with ``thresholds_invalid``.
"""

_TIGHTENABLE: Final = (
    "claim_support_min",
    "citation_precision_min",
    "adjudication_coverage_min",
)


@dataclass(frozen=True, slots=True)
class CitationEdge:
    """Value-free keys for one released citation.

    Adjudication records use ``claim_id`` and ``evidence_id`` to label a
    citation. Both derive from the envelope digest and positions, so they
    carry no claim or source text.

    Attributes:
        claim_id: ``<envelope_digest>/claims/<i>``.
        evidence_id: ``<envelope_digest>/claims/<i>/evidence/<j>``.
    """

    claim_id: str
    evidence_id: str


def citation_edges(envelope: GroundedGeneration) -> tuple[CitationEdge, ...]:
    """Return the adjudication keys for every released citation.

    Args:
        envelope: A grounded-generation envelope.

    Returns:
        One edge per (claim, evidence) pair in envelope order; empty for an
        abstaining envelope.
    """

    if type(envelope) is not GroundedGeneration:
        raise TypeError("envelope must be a GroundedGeneration")
    digest = envelope.envelope_digest
    return tuple(
        CitationEdge(
            claim_id=f"{digest}/claims/{index}",
            evidence_id=f"{digest}/claims/{index}/evidence/{position}",
        )
        for index, claim in enumerate(envelope.claims)
        for position in range(len(claim.evidence))
    )


def evaluate_citation_fidelity(
    capability: str,
    envelopes: Iterable[GroundedGeneration | Mapping[str, Any] | str],
    adjudications: Iterable[Mapping[str, Any] | ClinicianAdjudication] | None,
    *,
    sources: Iterable[str] | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> tuple[GateCheck, GateCheck]:
    """Gate one generative capability on citation fidelity.

    Args:
        capability: Capability code every envelope must carry.
        envelopes: Envelopes produced on the evaluation set, as objects,
            ``to_dict()`` payloads or ``to_json()`` strings.
        adjudications: Local clinician adjudications keyed by
            :func:`citation_edges`, each with a ``supports``,
            ``contradicts``, ``irrelevant`` or ``unclear`` label. ``None`` or
            an empty collection fails the support check.
        sources: Optional source texts of the evaluation set, held in memory
            only. When given, every text envelope's source must be present
            and every cited span must hash to the span digest it carries.
        thresholds: Optional stricter values for ``claim_support_min``,
            ``citation_precision_min`` or ``adjudication_coverage_min``.

    Returns:
        ``(citation_span_integrity, citation_support)`` checks. Their details
        carry counts, rates, the regulatory tier and thresholds only.
    """

    parsed, integrity = _span_integrity(capability, envelopes, sources)
    return integrity, _support(capability, parsed, adjudications, thresholds)


def _span_integrity(
    capability: object,
    envelopes: object,
    sources: object,
) -> tuple[list[GroundedGeneration], GateCheck]:
    reasons = dict.fromkeys(SPAN_INTEGRITY_REASONS, 0)
    parsed: list[GroundedGeneration] = []
    if type(capability) is not str or not capability:
        return parsed, GateCheck(
            CITATION_SPAN_INTEGRITY_GATE, False, "capability_invalid"
        )
    items = _collection(envelopes)
    texts = _sources(sources)
    if items is None or texts is False:
        return parsed, GateCheck(CITATION_SPAN_INTEGRITY_GATE, False, "input_invalid")
    claim_count = citation_count = duplicates = 0
    seen: set[str] = set()
    for item in items:
        envelope, code = _parse(item)
        if envelope is not None and envelope.capability != capability:
            envelope, code = None, "capability_mismatch"
        if envelope is not None and texts is not None:
            code = _check_source(envelope, texts)
            if code is not None:
                envelope = None
        if envelope is None:
            reasons[code or "envelope_invalid"] += 1
            continue
        digest = envelope.envelope_digest
        if digest in seen:
            # Identical envelopes share adjudication keys; count them once.
            duplicates += 1
            continue
        seen.add(digest)
        parsed.append(envelope)
        claim_count += len(envelope.claims)
        citation_count += sum(len(claim.evidence) for claim in envelope.claims)
    invalid = sum(reasons.values())
    details = {
        "envelope_count": len(items),
        "valid_envelope_count": len(parsed),
        "duplicate_envelope_count": duplicates,
        "invalid_envelope_count": invalid,
        "claim_count": claim_count,
        "citation_count": citation_count,
        "span_digests_checked": texts is not None,
        "invalid_reasons": reasons,
    }
    if not items:
        return parsed, GateCheck(
            CITATION_SPAN_INTEGRITY_GATE, False, "missing_evidence", details
        )
    if invalid:
        return parsed, GateCheck(
            CITATION_SPAN_INTEGRITY_GATE, False, "span_integrity_failed", details
        )
    return parsed, GateCheck(CITATION_SPAN_INTEGRITY_GATE, True, "ok", details)


def _support(
    capability: str,
    envelopes: Sequence[GroundedGeneration],
    adjudications: object,
    thresholds: object,
) -> GateCheck:
    if not envelopes:
        return GateCheck(CITATION_SUPPORT_GATE, False, "missing_evidence")
    tier = _gated_tier(capability, envelopes)
    policy = _thresholds(tier, thresholds)
    base = {"regulatory_tier": tier.value}
    if policy is None:
        return GateCheck(CITATION_SUPPORT_GATE, False, "thresholds_invalid", base)
    base["thresholds"] = policy.to_dict()
    edges: dict[tuple[str, str], str] = {}
    claims: list[str] = []
    for envelope in envelopes:
        for edge in citation_edges(envelope):
            edges[(edge.claim_id, edge.evidence_id)] = edge.claim_id
        claims.extend(
            f"{envelope.envelope_digest}/claims/{index}"
            for index in range(len(envelope.claims))
        )
    if not claims:
        return GateCheck(CITATION_SUPPORT_GATE, False, "no_released_claims", base)
    records = _adjudications(adjudications)
    if records is None:
        return GateCheck(CITATION_SUPPORT_GATE, False, "adjudication_invalid", base)
    if not records:
        return GateCheck(CITATION_SUPPORT_GATE, False, "missing_adjudication", base)
    labels: dict[tuple[str, str], set[str]] = {}
    unmatched = 0
    for record in records:
        key = (record.claim_id, record.evidence_id)
        if key not in edges:
            unmatched += 1
            continue
        labels.setdefault(key, set()).add(record.label)
    effective = {
        key: next(iter(values)) if len(values) == 1 else ADJUDICATION_UNCLEAR
        for key, values in labels.items()
    }
    counts = dict.fromkeys(ADJUDICATION_LABELS, 0)
    for label in effective.values():
        counts[label] += 1
    reviewed = len(effective)
    supported_claims = {
        edges[key] for key, label in effective.items() if label == ADJUDICATION_SUPPORTS
    }
    coverage = reviewed / len(edges)
    precision = counts[ADJUDICATION_SUPPORTS] / reviewed if reviewed else 0.0
    claim_support = len(supported_claims) / len(claims)
    details = {
        **base,
        "envelope_count": len(envelopes),
        "abstained_envelope_count": sum(
            envelope.abstention is not None for envelope in envelopes
        ),
        "claim_count": len(claims),
        "citation_count": len(edges),
        "adjudicated_citation_count": reviewed,
        "unadjudicated_citation_count": len(edges) - reviewed,
        "supporting_citation_count": counts[ADJUDICATION_SUPPORTS],
        "contradicting_citation_count": counts[ADJUDICATION_CONTRADICTS],
        "irrelevant_citation_count": counts[ADJUDICATION_IRRELEVANT],
        "unclear_citation_count": counts[ADJUDICATION_UNCLEAR],
        "supported_claim_count": len(supported_claims),
        "unmatched_adjudication_count": unmatched,
        "conflicting_adjudication_count": sum(
            len(values) > 1 for values in labels.values()
        ),
        "adjudication_coverage": coverage,
        "citation_precision": precision,
        "claim_support_rate": claim_support,
    }
    if unmatched:
        reason = "adjudication_mismatch"
    elif coverage < policy.adjudication_coverage_min:
        reason = "adjudication_incomplete"
    elif counts[ADJUDICATION_CONTRADICTS] > policy.contradicting_citation_max:
        reason = "contradicting_citation"
    elif claim_support < policy.claim_support_min:
        reason = "claim_support_below_threshold"
    elif precision < policy.citation_precision_min:
        reason = "citation_precision_below_threshold"
    else:
        return GateCheck(CITATION_SUPPORT_GATE, True, "ok", details)
    return GateCheck(CITATION_SUPPORT_GATE, False, reason, details)


def _parse(item: object) -> tuple[GroundedGeneration | None, str | None]:
    if type(item) is GroundedGeneration:
        return item, None
    try:
        if isinstance(item, str):
            return GroundedGeneration.from_json(item), None
        if isinstance(item, Mapping):
            return GroundedGeneration.from_dict(item), None
    except GroundedGenerationError as error:
        code = error.reason_code
        return None, code if code in _SPAN_CODES else "envelope_invalid"
    return None, "envelope_invalid"


def _check_source(envelope: GroundedGeneration, texts: Mapping[str, str]) -> str | None:
    if envelope.source.kind != "text":
        return None
    text = texts.get(envelope.source.digest)
    if text is None:
        return "source_missing"
    for claim in envelope.claims:
        for evidence in claim.evidence:
            try:
                expected = text_span_evidence(
                    text, evidence.start, evidence.end, source=envelope.source
                )
            except GroundedGenerationError as error:
                return (
                    error.reason_code
                    if error.reason_code in _SPAN_CODES
                    else ("reference_mismatch")
                )
            if expected.ref.digest != evidence.ref.digest:
                return "reference_mismatch"
    return None


def _sources(value: object) -> Mapping[str, str] | None | bool:
    if value is None:
        return None
    items = _collection(value)
    if items is None or any(type(text) is not str for text in items):
        return False
    try:
        return {GroundingSource.for_text(text).digest: text for text in items}
    except GroundedGenerationError:
        return False


def _collection(value: object) -> tuple[Any, ...] | None:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or value is None:
        return None
    try:
        return tuple(value)  # type: ignore[call-overload]
    except TypeError:
        return None


def _adjudications(value: object) -> tuple[ClinicianAdjudication, ...] | None:
    if value is None:
        return ()
    items = _collection(value)
    if items is None:
        return None
    try:
        return tuple(
            item
            if type(item) is ClinicianAdjudication
            else ClinicianAdjudication.from_mapping(item)
            for item in items
        )
    except (CitationSupportError, TypeError, ValueError):
        return None


def _gated_tier(
    capability: str, envelopes: Sequence[GroundedGeneration]
) -> RegulatoryTier:
    tiers = {envelope.regulatory_tier for envelope in envelopes}
    try:
        tiers.add(load_intended_use_registry().resolve(capability).regulatory_tier)
    except (IntendedUseError, TypeError):
        pass
    return max(tiers, key=_TIER_ORDER.index)


def _thresholds(
    tier: RegulatoryTier, overrides: object
) -> CitationFidelityThresholds | None:
    policy = CITATION_FIDELITY_THRESHOLDS[tier]
    if overrides is None:
        return policy
    if not isinstance(overrides, Mapping) or not set(overrides) <= set(_TIGHTENABLE):
        return None
    values = policy.to_dict()
    for name, value in overrides.items():
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not values[name] <= value <= 1
        ):
            return None
        values[name] = float(value)
    return CitationFidelityThresholds(**values)  # type: ignore[arg-type]


__all__ = [
    "CITATION_FIDELITY_THRESHOLDS",
    "CITATION_SPAN_INTEGRITY_GATE",
    "CITATION_SUPPORT_GATE",
    "SPAN_INTEGRITY_REASONS",
    "CitationEdge",
    "CitationFidelityThresholds",
    "citation_edges",
    "evaluate_citation_fidelity",
]
