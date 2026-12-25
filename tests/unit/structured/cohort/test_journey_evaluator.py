"""Offline Journey membership and extraction-loader parity."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from openmed.clinical.journey import JourneySnapshot
from openmed.clinical.journey_contracts import ClinicalFact, derived_opaque_id
from openmed.interop.omop import (
    deterministic_omop_id,
    load_grounded_jsonl,
    write_omop_duckdb,
)
from openmed.interop.omop.fact_projection import OmopConceptMapping
from openmed.structured.cohort import (
    AssertionFilter,
    ConceptSet,
    Criterion,
    Expression,
    LocalSavedCohortStore,
    MembershipState,
    OccurrenceCount,
    PhenotypeDefinition,
    TemporalWindow,
    load_athena_hierarchy,
    resolve_phenotype,
    save_cohort_definition,
)
from openmed.structured.cohort.journey import CohortEvaluator
from openmed.structured.store import StoreState

DIGEST = "sha256:" + "a" * 64
SUBJECT = derived_opaque_id("patient", 1)
SNAPSHOT = JourneySnapshot.at(SUBJECT, 1)
MAPPING = OmopConceptMapping(
    "mapped", "local", "synthetic", 1, 10, "OMOP", None, "mapped", DIGEST
)


def _fact(i, kind="condition", **attributes):
    return ClinicalFact(
        fact_id=derived_opaque_id("fact", i),
        subject_id=SUBJECT,
        fact_type=kind,
        status="active",
        value="synthetic private value",
        evidence_ids=(derived_opaque_id("evidence", i),),
        derivation_hash=DIGEST,
        attributes={
            "assertion": "affirmed",
            "note": "synthetic private note",
            **attributes,
        },
        effective_time={"start": f"2026-01-{i:02}"},
    )


def _version(expression=None):
    return save_cohort_definition(
        PhenotypeDefinition(
            "synthetic",
            "Synthetic",
            (ConceptSet("target", "omop", (10,)),),
            expression or Expression.leaf(Criterion("match", "target")),
        )
    )


def _evaluate(facts, expression=None):
    evaluator = CohortEvaluator(SNAPSHOT, facts, {f.fact_id: MAPPING for f in facts})
    result = evaluator.evaluate(_version(expression))
    assert result.ok
    return result.value


def test_only_matching_fact_and_all_its_evidence_are_saved():
    first = replace(
        _fact(1),
        evidence_ids=(_fact(1).evidence_ids[0], derived_opaque_id("evidence", 3)),
    )
    facts = [first, _fact(2, assertion="negated")]
    run = _evaluate(
        facts, Expression.leaf(Criterion("match", "target", OccurrenceCount(1, 1)))
    )
    (member,) = run.memberships
    assert member.eligible
    assert {(e.fact_id, e.evidence_id) for e in member.criteria[0].evidence} == {
        (first.fact_id, i) for i in first.evidence_ids
    }
    assert "synthetic private" not in run.to_json()
    negative = Expression.leaf(
        Criterion(
            "negative", "target", assertion=AssertionFilter(negation=("negated",))
        )
    )
    (evidence,) = _evaluate(facts, negative).memberships[0].criteria[0].evidence
    assert evidence.fact_id == facts[1].fact_id


@pytest.mark.parametrize(
    "axis,value",
    [
        ("experiencer", "family"),
        ("assertion", "conditional"),
        ("assertion", "uncertain"),
        ("certainty", "uncertain"),
        ("temporality", "historical"),
    ],
)
def test_context_filter(axis, value):
    rule = AssertionFilter(
        experiencer=("patient",), certainty=("certain",), temporality=("recent",)
    )
    attrs = dict(experiencer="patient", certainty="certain", temporality="recent")
    expression = Expression.leaf(Criterion("match", "target", assertion=rule))
    assert _evaluate([_fact(1, **attrs)], expression).memberships[0].eligible
    attrs[axis] = value
    assert (
        _evaluate([_fact(1, **attrs)], expression).memberships[0].state
        == MembershipState.NOT_MET
    )


def test_missing_assertion_cannot_be_hidden_by_or():
    missing = replace(_fact(2), attributes={})
    expression = Expression.any_of(
        Expression.leaf(Criterion("all", "target")),
        Expression.leaf(
            Criterion("early", "target", temporal=TemporalWindow(end_date="2026-01-01"))
        ),
    )
    member = _evaluate([_fact(1), missing], expression).memberships[0]
    assert member.state == MembershipState.UNKNOWN
    assert member.criteria[0].reason_codes == ("assertion_missing",)
    assert member.criteria[1].state == MembershipState.MET


@pytest.mark.parametrize("exclude", [False, True])
def test_normalized_unknown_assertion_requires_review(exclude):
    rule = Expression.leaf(Criterion("match", "target"))
    expression = Expression.exclude(rule) if exclude else rule
    member = _evaluate([_fact(1, assertion="unknown")], expression).memberships[0]
    assert member.state == MembershipState.UNKNOWN
    assert member.criteria[0].state == MembershipState.UNKNOWN
    assert member.criteria[0].reason_codes == ("assertion_missing",)
    assert not member.criteria[0].evidence


def test_duplicate_facts_cannot_inflate_counts():
    fact = _fact(1)
    with pytest.raises(ValueError, match="unique"):
        _evaluate([fact, fact])


def test_mapping_coverage_and_vocabulary():
    facts = [_fact(i) for i in range(1, 6)]
    mappings = {
        f.fact_id: replace(MAPPING, state=s, standard_concept_id=0, reason_code=s)
        for f, s in zip(facts, ("unmapped", "ambiguous", "rejected"))
    }
    mappings[facts[3].fact_id] = replace(MAPPING, standard_vocabulary="other")
    facts.append(_fact(6, "laboratory"))
    mappings[facts[-1].fact_id] = MAPPING
    run = CohortEvaluator(SNAPSHOT, facts, mappings).evaluate(_version()).value
    assert run.coverage.unmapped_source_count == 4
    assert run.memberships[0].state == MembershipState.NOT_MET


def test_count_facts_once_across_overlapping_windows():
    facts = [
        _fact(1, "procedure"),
        _fact(2, "observation"),
        replace(
            _fact(3, "medication"), effective_time={"instant": "2026-01-03T12:00Z"}
        ),
        _fact(4),
        replace(_fact(5), effective_time={}),
        replace(_fact(6), effective_time={"start": "2026-01-02T12:00+0100"}),
    ]
    anchor = Expression.leaf(
        Criterion("anchor", "target", temporal=TemporalWindow(end_date="2026-01-02"))
    )
    window = TemporalWindow(
        start_date="2026-01-02", anchor_criterion="anchor", days_after=1
    )

    def match(count):
        leaf = Expression.leaf(Criterion("events", "target", count, temporal=window))
        return _evaluate(facts, Expression.all_of(leaf, anchor)).memberships[0]

    member = match(OccurrenceCount(2, 2))
    assert member.eligible
    assert {e.fact_id for e in member.criteria[0].evidence} == {
        facts[0].fact_id,
        facts[1].fact_id,
    }
    evidence = member.criteria[1].evidence
    assert {e.fact_id for e in evidence} == {facts[1].fact_id, facts[2].fact_id}
    assert all(e.time_window_id.startswith("window_") for e in evidence)
    assert not match(OccurrenceCount(3)).eligible
    assert not match(OccurrenceCount(1, 1)).eligible


@pytest.mark.integration
def test_store_detects_revision_change_even_with_same_membership(tmp_path):
    fact = _fact(1)

    def evaluator(snapshot, candidate=fact, mapping=MAPPING):
        return CohortEvaluator(snapshot, [candidate], {candidate.fact_id: mapping})

    store = LocalSavedCohortStore(tmp_path)
    version = _version()
    run = evaluator(SNAPSHOT).evaluate(version).value
    assert store.put_definition(version).ok
    assert store.put_execution(run).ok
    key = run.manifest.execution_id
    assert store.rerun(key, evaluator(SNAPSHOT)).ok
    assert (
        store.rerun(key, evaluator(JourneySnapshot.at(SUBJECT, 2))).state
        == StoreState.CONFLICT
    )
    changed_fact = evaluator(SNAPSHOT, replace(fact, effective_time={}))
    changed_mapping = evaluator(SNAPSHOT, mapping=replace(MAPPING, source_code="other"))
    assert store.rerun(key, changed_fact).state == StoreState.CONFLICT
    assert store.rerun(key, changed_mapping).state == StoreState.CONFLICT
    with pytest.raises(ValueError):
        evaluator(JourneySnapshot.at(derived_opaque_id("patient", 2), 1)).evaluate(
            version
        )


@pytest.mark.integration
def test_extraction_loader_parity():
    root = Path(__file__).resolve().parents[3] / "fixtures/cohort"
    source = root / "synthetic_grounded.jsonl"
    hierarchy = load_athena_hierarchy(root / "athena")
    definition = PhenotypeDefinition.load(
        root / "phenotypes/diabetes_on_metformin.json"
    )
    connection = write_omop_duckdb(load_grounded_jsonl(source))
    try:
        expected = resolve_phenotype(
            definition, connection, hierarchy=hierarchy
        ).patient_ids
    finally:
        connection.close()
    patients = {}
    mappings = {}
    for i, line in enumerate(source.read_text().splitlines(), 1):
        row = json.loads(line)
        (entity,) = row["entities"]
        context = entity["context"]
        context["assertion"] = context.pop("negation")
        kind = {"Condition": "condition", "Drug": "medication"}[entity["domain_id"]]
        person = deterministic_omop_id("person", row["person_id"])
        fact = replace(
            _fact(i, kind, **context),
            subject_id=derived_opaque_id("patient", person),
            effective_time={"instant": row["note_date"]},
        )
        patients.setdefault(person, []).append(fact)
        mappings[fact.fact_id] = replace(
            MAPPING, standard_concept_id=entity["concept_id"]
        )
    version = save_cohort_definition(definition)
    actual = set()
    for person, facts in patients.items():
        evaluator = CohortEvaluator(
            JourneySnapshot.at(facts[0].subject_id, 1),
            facts,
            mappings,
            hierarchy=hierarchy,
        )
        run = evaluator.evaluate(version).value
        if run.memberships[0].eligible:
            actual.add(person)
    assert 0 < len(actual) < len(patients)
    assert actual == set(expected)
