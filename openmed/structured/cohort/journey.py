"""Local, review-only evaluation of saved phenotypes over Journey facts."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from openmed.clinical.journey import JourneySnapshot
from openmed.clinical.journey_contracts import (
    ClinicalFact,
    canonical_digest,
    derived_opaque_id,
)
from openmed.core.iso_temporal import parse_iso_datetime
from openmed.interop.omop.fact_projection import OmopConceptMapping
from openmed.structured.store import StoreResult

from .dsl import Criterion, TemporalWindow
from .exchange import CohortSourceSnapshot
from .resolver import CohortCoverage, ConceptHierarchy, _temporal_order
from .saved import (
    CohortDefinitionVersion,
    CohortEvaluationContext,
    CohortExecution,
    CohortMembership,
    CriterionMembership,
    MembershipEvidence,
    MembershipState,
    SavedCohortConflictError,
    build_cohort_execution,
    evaluate_membership_expression,
)


def _day(fact: ClinicalFact) -> date | None:
    """Use the effective calendar day without inventing missing precision."""
    time = fact.effective_time
    value = time.get("instant") or time.get("start") or time.get("value")
    if not isinstance(value, str):
        return None
    try:
        return parse_iso_datetime(value).date()
    except ValueError:
        return None


def _in_window(day: date | None, window: TemporalWindow, anchors: set[date]) -> bool:
    """Match inclusive bounds against any anchor event before occurrence counts."""
    if day is None:
        return False
    if window.start_date and day.isoformat() < window.start_date:
        return False
    if window.end_date and day.isoformat() > window.end_date:
        return False
    return window.anchor_criterion is None or any(
        -(window.days_before or 0) <= (day - anchor).days <= (window.days_after or 0)
        for anchor in anchors
    )


def _criterion(
    rule: Criterion, candidates: Sequence[ClinicalFact], anchors: set[date]
) -> tuple[CriterionMembership, set[date]]:
    """Count matching facts independently of their number of evidence pointers."""
    window = rule.temporal
    window_id = (
        derived_opaque_id("window", rule.id, window.to_dict()) if window else None
    )
    allowed = rule.assertion.to_dict()
    allowed["assertion"] = allowed.pop("negation")
    days = set()
    evidence: list[MembershipEvidence] = []
    count = 0
    missing = False
    for fact in candidates:
        day = _day(fact)
        if window and not _in_window(day, window, anchors):
            continue
        attrs = fact.attributes
        if not attrs.get("assertion") or attrs["assertion"] == "unknown":
            missing = True
            continue
        # The extraction loader marks hypothetical mentions as absent (term_exists=N).
        if (
            attrs.get("temporality") == "hypothetical"
            and "negated" not in allowed["assertion"]
        ):
            continue
        if any(attrs.get(axis) not in values for axis, values in allowed.items()):
            continue
        count += 1
        if day is not None:
            days.add(day)
        evidence.extend(
            MembershipEvidence(key, fact.fact_id, window_id)
            for key in fact.evidence_ids
        )

    bounds = rule.occurrence
    if missing:
        state = MembershipState.UNKNOWN
    elif count < bounds.minimum or (
        bounds.maximum is not None and count > bounds.maximum
    ):
        state = MembershipState.NOT_MET
    else:
        state = MembershipState.MET
    return CriterionMembership(
        rule.id, state, tuple(evidence), ("assertion_missing",) if missing else ()
    ), days


@dataclass(frozen=True, slots=True, repr=False)
class CohortEvaluator:
    """Evaluate one subject's complete Journey revision for analytical review.

    Args:
        snapshot: Subject and revision identifying the supplied facts.
        facts: Clinical facts collected at that revision across all pages.
        mappings: Caller-owned concept decisions keyed by fact ID.
        hierarchy: Required for concept sets that include descendants.
    """

    snapshot: JourneySnapshot
    facts: Sequence[ClinicalFact]
    mappings: Mapping[str, OmopConceptMapping]
    hierarchy: ConceptHierarchy | None = None

    def evaluate(
        self, version: CohortDefinitionVersion
    ) -> StoreResult[CohortExecution]:
        """Build a saved execution for this snapshot without writing to the store."""
        definition = version.definition
        facts = sorted(self.facts, key=lambda f: f.fact_id)
        if any(f.subject_id != self.snapshot.subject_id for f in facts) or len(
            {f.fact_id for f in facts}
        ) != len(facts):
            raise ValueError(
                "Journey facts must be unique and belong to the snapshot subject"
            )
        source = CohortSourceSnapshot(
            snapshot_id=self.snapshot.snapshot_id,
            digest=canonical_digest(
                {
                    "snapshot": self.snapshot.to_dict(),
                    "facts": [f.to_dict() for f in facts],
                }
            ),
            schema_version=self.snapshot.schema_version,
        )
        mapped = []
        decisions = {}
        unmapped = 0
        for fact in facts:
            if fact.fact_type not in {
                "condition",
                "medication",
                "procedure",
                "observation",
            }:
                continue
            mapping = self.mappings.get(fact.fact_id)
            if mapping:
                decisions[fact.fact_id] = mapping.outcome_id
            if mapping is None or mapping.requires_review:
                unmapped += 1
            else:
                mapped.append((fact, mapping))

        expanded = {}
        candidates = {}
        for concept in definition.concept_sets:
            ids = concept.concept_ids
            if concept.include_descendants:
                if self.hierarchy is None:
                    raise ValueError("descendant matching requires a concept hierarchy")
                ids = self.hierarchy.expand(ids)
            expanded[concept.id] = ids
            targets = set(ids)
            candidates[concept.id] = [
                f
                for f, m in mapped
                if m.standard_concept_id in targets
                and m.standard_vocabulary.lower() == concept.vocabulary.lower()
            ]

        criteria = []
        days: dict[str, set[date]] = {}
        for rule in _temporal_order(definition.criteria()):
            anchor = rule.temporal.anchor_criterion if rule.temporal else None
            result, days[rule.id] = _criterion(
                rule, candidates[rule.concept_set], days[anchor] if anchor else set()
            )
            criteria.append(result)
        membership = CohortMembership(
            self.snapshot.subject_id,
            evaluate_membership_expression(definition.expression, criteria),
            tuple(criteria),
        )
        return build_cohort_execution(
            version,
            source_snapshot=source,
            vocabulary_digest=canonical_digest(
                {"decisions": decisions, "expanded": expanded}
            ),
            policy_digest=canonical_digest({"missing_assertion": "unknown"}),
            evaluator_version="journey-1.0",
            memberships=(membership,),
            coverage=CohortCoverage(
                source_patient_count=1, unmapped_source_count=unmapped
            ),
        )

    def __call__(
        self, context: CohortEvaluationContext
    ) -> tuple[CohortMembership, ...]:
        """Refuse changed inputs even if they yield the same membership digest."""
        run = self.evaluate(context.definition_version).value
        if run is None or run.manifest != context.manifest:
            raise SavedCohortConflictError("Journey execution inputs changed")
        return run.memberships
