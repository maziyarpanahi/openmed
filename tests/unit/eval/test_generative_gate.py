"""Release gates for generative capabilities (#4992)."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from openmed.clinical.grounded_generation import (
    ClaimDraft,
    GroundingSource,
    build_grounded_generation,
    image_region_evidence,
    text_span_evidence,
)
from openmed.eval.generative_gate import (
    CITATION_FIDELITY_THRESHOLDS,
    SPAN_INTEGRITY_REASONS,
    OmissionCase,
    OmissionClassPolicy,
    OmissionTruth,
    citation_edges,
    evaluate_citation_fidelity,
    evaluate_generative_gate,
    evaluate_generative_omissions,
    evaluate_quantized_citation_delta,
    omission_class_id,
)

SENTINEL = "SYNTHETIC-SENTINEL-Osprey-2093"
SOURCES = (
    f"Synthetic note one. {SENTINEL} takes aspirin daily. Walks every day.",
    "Synthetic note two. Metformin was started. Follow-up in two weeks.",
)


def _envelope(source_text, sentences, *, tier="assistive_review", **extra):
    drafts = []
    for sentence in sentences:
        start = source_text.index(sentence)
        drafts.append(
            ClaimDraft(
                text=f"{SENTINEL} claim: {sentence}",
                evidence=(
                    text_span_evidence(source_text, start, start + len(sentence)),
                ),
            )
        )
    return build_grounded_generation(
        GroundingSource.for_text(source_text),
        drafts,
        capability=extra.pop("capability", "generate_text"),
        regulatory_tier=tier,
        **extra,
    )


def _pair():
    return (
        _envelope(SOURCES[0], ("takes aspirin daily.", "Walks every day.")),
        _envelope(SOURCES[1], ("Metformin was started.",)),
    )


def _adjudicate(envelopes, label="supports", overrides=None):
    overrides = overrides or {}
    return [
        {
            "claim_id": edge.claim_id,
            "evidence_id": edge.evidence_id,
            "label": overrides.get(index, label),
        }
        for index, edge in enumerate(
            edge for envelope in envelopes for edge in citation_edges(envelope)
        )
    ]


def _assert_value_free(*checks):
    serialized = json.dumps([check.to_dict() for check in checks], sort_keys=True)
    assert SENTINEL not in serialized
    for source in SOURCES:
        assert source not in serialized
    assert "aspirin" not in serialized and "Metformin" not in serialized
    return serialized


def test_citation_fidelity_passes_with_full_supporting_adjudication():
    envelopes = _pair()

    integrity, support = evaluate_citation_fidelity(
        "generate_text", envelopes, _adjudicate(envelopes), sources=SOURCES
    )

    assert (integrity.gate, integrity.passed, integrity.reason) == (
        "citation_span_integrity",
        True,
        "ok",
    )
    assert integrity.details["envelope_count"] == 2
    assert integrity.details["claim_count"] == 3
    assert integrity.details["citation_count"] == 3
    assert integrity.details["span_digests_checked"] is True
    assert set(integrity.details["invalid_reasons"]) == set(SPAN_INTEGRITY_REASONS)
    assert (support.gate, support.passed, support.reason) == (
        "citation_support",
        True,
        "ok",
    )
    assert support.details["regulatory_tier"] == "assistive_review"
    assert support.details["claim_support_rate"] == 1.0
    assert support.details["citation_precision"] == 1.0
    assert support.details["adjudication_coverage"] == 1.0
    assert support.details["thresholds"] == (
        CITATION_FIDELITY_THRESHOLDS["assistive_review"].to_dict()
    )
    _assert_value_free(integrity, support)


@pytest.mark.parametrize("adjudications", [None, []])
def test_citation_support_without_adjudication_fails_closed(adjudications):
    integrity, support = evaluate_citation_fidelity(
        "generate_text", _pair(), adjudications
    )

    assert integrity.passed is True
    assert support.passed is False
    assert support.reason == "missing_adjudication"
    _assert_value_free(integrity, support)


def test_citation_invalid_offset_fails_span_integrity_whatever_support():
    good = _envelope(SOURCES[1], ("Metformin was started.",))
    broken = _pair()[0].to_dict()
    location = broken["claims"][0]["evidence"][0]["ref"]["location"]
    location["end"] = len(SOURCES[0]) + 5

    integrity, support = evaluate_citation_fidelity(
        "generate_text", [broken, good], _adjudicate([good])
    )

    assert integrity.passed is False
    assert integrity.reason == "span_integrity_failed"
    assert integrity.details["invalid_reasons"]["reference_out_of_bounds"] == 1
    assert integrity.details["invalid_envelope_count"] == 1
    assert support.passed is True and support.details["claim_support_rate"] == 1.0
    _assert_value_free(integrity, support)


def test_citation_span_digest_and_source_checks_need_matching_source_text():
    payload = _pair()[0].to_dict()
    payload["claims"][0]["evidence"][0]["ref"]["digest"] = (
        "sha256:" + hashlib.sha256(b"other span").hexdigest()
    )

    unchecked, _ = evaluate_citation_fidelity("generate_text", [payload], None)
    checked, _ = evaluate_citation_fidelity(
        "generate_text", [payload], None, sources=SOURCES
    )
    missing, _ = evaluate_citation_fidelity(
        "generate_text", _pair(), None, sources=SOURCES[:1]
    )

    assert unchecked.passed is True
    assert unchecked.details["span_digests_checked"] is False
    assert checked.passed is False
    assert checked.details["invalid_reasons"]["reference_mismatch"] == 1
    assert missing.passed is False
    assert missing.details["invalid_reasons"]["source_missing"] == 1


def test_citation_reference_to_another_source_fails_span_integrity():
    payload = _pair()[0].to_dict()
    other = GroundingSource.for_text(SOURCES[1])
    payload["claims"][0]["evidence"][0]["ref"]["locator"] = other.locator

    integrity, _ = evaluate_citation_fidelity("generate_text", [payload], None)

    assert integrity.passed is False
    assert integrity.details["invalid_reasons"]["reference_foreign_source"] == 1


def test_citation_envelopes_of_another_capability_or_malformed_fail():
    envelopes = _pair()
    other = _envelope(SOURCES[1], ("Metformin was started.",), capability="brief")

    integrity, _ = evaluate_citation_fidelity(
        "generate_text", [*envelopes, other, {"schema_version": 1}, 42], None
    )

    assert integrity.passed is False
    assert integrity.details["invalid_reasons"]["capability_mismatch"] == 1
    assert integrity.details["invalid_reasons"]["envelope_invalid"] == 2
    for bad in ("not a collection", None, {"a": 1}):
        check, support = evaluate_citation_fidelity("generate_text", bad, None)
        assert (check.passed, check.reason) == (False, "input_invalid")
        assert (support.passed, support.reason) == (False, "missing_evidence")
    empty, _ = evaluate_citation_fidelity("generate_text", [], None)
    assert (empty.passed, empty.reason) == (False, "missing_evidence")


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({0: "contradicts"}, "contradicting_citation"),
        ({0: "irrelevant", 1: "unclear"}, "claim_support_below_threshold"),
    ],
)
def test_citation_support_fails_on_adjudicated_labels(overrides, reason):
    envelopes = _pair()

    _, support = evaluate_citation_fidelity(
        "generate_text", envelopes, _adjudicate(envelopes, overrides=overrides)
    )

    assert (support.passed, support.reason) == (False, reason)
    _assert_value_free(support)


def test_citation_precision_counts_every_cited_span():
    source = SOURCES[0]
    first, second = "takes aspirin daily.", "Walks every day."
    spans = [
        text_span_evidence(source, source.index(text), source.index(text) + len(text))
        for text in (first, second)
    ]
    envelope = build_grounded_generation(
        GroundingSource.for_text(source),
        [ClaimDraft(text=f"{SENTINEL} claim", evidence=tuple(spans))],
        capability="generate_text",
        regulatory_tier="assistive_review",
    )

    _, support = evaluate_citation_fidelity(
        "generate_text", [envelope], _adjudicate([envelope], overrides={1: "unclear"})
    )

    assert support.details["claim_support_rate"] == 1.0
    assert support.details["citation_precision"] == 0.5
    assert (support.passed, support.reason) == (
        False,
        "citation_precision_below_threshold",
    )


def test_citation_support_fails_on_incomplete_unmatched_or_conflicting_review():
    envelopes = _pair()
    full = _adjudicate(envelopes)

    _, partial = evaluate_citation_fidelity("generate_text", envelopes, full[:-1])
    stray = [*full, {"claim_id": "x/claims/0", "evidence_id": "y", "label": "supports"}]
    _, unmatched = evaluate_citation_fidelity("generate_text", envelopes, stray)
    conflict = [*full, {**full[0], "label": "irrelevant"}]
    _, conflicting = evaluate_citation_fidelity("generate_text", envelopes, conflict)
    _, malformed = evaluate_citation_fidelity(
        "generate_text", envelopes, [{"claim_id": "x", "label": "maybe"}]
    )

    assert (partial.passed, partial.reason) == (False, "adjudication_incomplete")
    assert partial.details["unadjudicated_citation_count"] == 1
    assert (unmatched.passed, unmatched.reason) == (False, "adjudication_mismatch")
    assert conflicting.passed is False
    assert conflicting.details["conflicting_adjudication_count"] == 1
    assert conflicting.details["unclear_citation_count"] == 1
    assert (malformed.passed, malformed.reason) == (False, "adjudication_invalid")


def _many_claims(tier):
    source = " ".join(f"Finding {index:02d} noted." for index in range(25))
    sentences = [f"Finding {index:02d} noted." for index in range(25)]
    return _envelope(source, sentences, tier=tier)


def test_citation_thresholds_follow_the_regulatory_tier():
    assistive = _many_claims("assistive_review")
    restricted = _many_claims("restricted")

    _, relaxed = evaluate_citation_fidelity(
        "generate_text", [assistive], _adjudicate([assistive], overrides={0: "unclear"})
    )
    _, strict = evaluate_citation_fidelity(
        "generate_text",
        [restricted],
        _adjudicate([restricted], overrides={0: "unclear"}),
    )

    assert relaxed.details["claim_support_rate"] == pytest.approx(0.96)
    assert relaxed.passed is True
    assert strict.details["regulatory_tier"] == "restricted"
    assert (strict.passed, strict.reason) == (False, "claim_support_below_threshold")


def test_citation_tier_is_never_looser_than_the_declared_capability_tier():
    envelope = _many_claims("non_clinical")

    _, support = evaluate_citation_fidelity(
        "generate_text", [envelope], _adjudicate([envelope])
    )

    assert support.details["regulatory_tier"] == "assistive_review"


def test_citation_threshold_overrides_may_only_tighten():
    envelope = _many_claims("assistive_review")
    adjudications = _adjudicate([envelope], overrides={0: "unclear"})

    _, tighter = evaluate_citation_fidelity(
        "generate_text",
        [envelope],
        adjudications,
        thresholds={"claim_support_min": 0.99},
    )
    assert (tighter.passed, tighter.reason) == (False, "claim_support_below_threshold")
    assert tighter.details["thresholds"]["claim_support_min"] == 0.99
    for loose in (
        {"claim_support_min": 0.5},
        {"adjudication_coverage_min": 0.9},
        {"contradicting_citation_max": 3},
        {"claim_support_min": float("nan")},
        ["claim_support_min"],
    ):
        _, check = evaluate_citation_fidelity(
            "generate_text", [envelope], adjudications, thresholds=loose
        )
        assert (check.passed, check.reason) == (False, "thresholds_invalid")


def test_citation_abstaining_capability_cannot_pass():
    abstained = build_grounded_generation(
        GroundingSource.for_text(SOURCES[0]),
        [ClaimDraft(text=f"{SENTINEL} uncited")],
        capability="generate_text",
        regulatory_tier="assistive_review",
    )

    integrity, support = evaluate_citation_fidelity("generate_text", [abstained], [])

    assert integrity.passed is True
    assert (support.passed, support.reason) == (False, "no_released_claims")


def test_citation_edges_are_value_free_and_stable_across_json():
    envelope = _pair()[0]
    restored = type(envelope).from_json(envelope.to_json())

    edges = citation_edges(envelope)

    assert edges == citation_edges(restored)
    assert len(edges) == 2
    assert all(edge.claim_id.startswith(envelope.envelope_digest) for edge in edges)
    assert SENTINEL not in repr(edges)
    with pytest.raises(TypeError):
        citation_edges(envelope.to_dict())


def test_citation_duplicate_envelopes_are_counted_once():
    envelope = _pair()[0]
    payload = copy.deepcopy(envelope.to_dict())

    integrity, support = evaluate_citation_fidelity(
        "generate_text",
        [envelope, payload, envelope.to_json()],
        _adjudicate([envelope]),
    )

    assert integrity.passed is True
    assert integrity.details["duplicate_envelope_count"] == 2
    assert support.passed is True and support.details["claim_count"] == 2


def test_citation_image_envelopes_use_the_restricted_tier():
    source = GroundingSource.for_image(
        "d" * 64, width=8, height=6, media_type="image/png"
    )
    envelope = build_grounded_generation(
        source,
        [
            ClaimDraft(
                text=f"{SENTINEL} opacity",
                evidence=(image_region_evidence(source, (1, 0, 8, 6)),),
            )
        ],
        capability="visual_qa",
        regulatory_tier="restricted",
    )

    integrity, support = evaluate_citation_fidelity(
        "visual_qa", [envelope], _adjudicate([envelope]), sources=SOURCES
    )

    assert integrity.passed is True
    assert support.passed is True
    assert support.details["regulatory_tier"] == "restricted"
    _assert_value_free(integrity, support)


EXTRACT_SOURCE = (
    "Synthetic note. Medication: aspirin 81 mg daily. Allergy: penicillin. "
    "Problem: asthma. Problem: eczema."
)


def _extraction(items, *, capability="generate_text"):
    drafts = []
    for class_name, text in items:
        start = EXTRACT_SOURCE.index(text)
        drafts.append(
            ClaimDraft(
                text=f"{SENTINEL} {text}",
                evidence=(
                    text_span_evidence(EXTRACT_SOURCE, start, start + len(text)),
                ),
                claim_class=class_name,
            )
        )
    return build_grounded_generation(
        GroundingSource.for_text(EXTRACT_SOURCE),
        drafts,
        capability=capability,
        regulatory_tier="assistive_review",
    )


def _truth(class_name, text=None):
    if text is None:
        return OmissionTruth(class_name)
    start = EXTRACT_SOURCE.index(text)
    return OmissionTruth(class_name, start, start + len(text))


TRUTH = (
    _truth("medication", "aspirin 81 mg daily"),
    _truth("allergy", "penicillin"),
    _truth("problem", "asthma"),
    _truth("problem", "eczema"),
    _truth("allergy_status"),
)
POLICIES = (
    OmissionClassPolicy("medication", severity_weight=5, mandatory=True),
    OmissionClassPolicy("allergy", severity_weight=5, mandatory=True),
    OmissionClassPolicy("allergy_status", severity_weight=3, mandatory=True),
    OmissionClassPolicy("problem", severity_weight=1, omission_limit=1),
)
COMPLETE = (
    ("medication", "aspirin 81 mg daily"),
    ("allergy", "penicillin"),
    ("allergy_status", "Allergy: penicillin"),
    ("problem", "asthma"),
    ("problem", "eczema"),
)


def _assert_omission_value_free(check):
    serialized = json.dumps(check.to_dict(), sort_keys=True)
    for token in (SENTINEL, "aspirin", "penicillin", "asthma", "medication"):
        assert token not in serialized
    assert "allergy" not in serialized and "problem" not in serialized
    return serialized


def test_omission_complete_extraction_passes():
    check = evaluate_generative_omissions(
        "generate_text", [OmissionCase(_extraction(COMPLETE), TRUTH)], POLICIES
    )

    assert (check.gate, check.passed, check.reason) == ("omission_budget", True, "ok")
    assert check.details["fact_count"] == 5 and check.details["omitted_count"] == 0
    classes = {row["class_id"]: row for row in check.details["classes"]}
    assert classes[omission_class_id("problem")]["fact_count"] == 2
    _assert_omission_value_free(check)


def test_omission_of_one_mandatory_class_fails_when_others_are_complete():
    without_allergy = [item for item in COMPLETE if item[0] != "allergy"]

    check = evaluate_generative_omissions(
        "generate_text", [OmissionCase(_extraction(without_allergy), TRUTH)], POLICIES
    )

    assert (check.passed, check.reason) == (False, "mandatory_class_omitted")
    classes = {row["class_id"]: row for row in check.details["classes"]}
    allergy = classes[omission_class_id("allergy")]
    assert allergy["omitted_count"] == 1 and allergy["passed"] is False
    assert all(
        row["omitted_count"] == 0
        for class_id, row in classes.items()
        if class_id != omission_class_id("allergy")
    )
    _assert_omission_value_free(check)


def test_omission_of_a_required_field_without_span_fails():
    without_status = [item for item in COMPLETE if item[0] != "allergy_status"]

    check = evaluate_generative_omissions(
        "generate_text", [OmissionCase(_extraction(without_status), TRUTH)], POLICIES
    )

    assert (check.passed, check.reason) == (False, "mandatory_class_omitted")


def test_omission_of_optional_class_within_budget_passes():
    without_eczema = [item for item in COMPLETE if item[1] != "eczema"]

    check = evaluate_generative_omissions(
        "generate_text", [OmissionCase(_extraction(without_eczema), TRUTH)], POLICIES
    )

    assert (check.passed, check.reason) == (True, "ok")
    assert check.details["omitted_count"] == 1
    assert check.details["weighted_omissions"] == 1


def test_omission_of_optional_class_over_budget_fails_without_compensation():
    optional_only = [item for item in COMPLETE if item[0] != "problem"]

    check = evaluate_generative_omissions(
        "generate_text", [OmissionCase(_extraction(optional_only), TRUTH)], POLICIES
    )

    assert (check.passed, check.reason) == (False, "class_omission_budget_exceeded")


def test_omission_needs_the_claim_class_and_an_overlapping_span():
    wrong_class = [
        ("problem" if name == "medication" else name, text) for name, text in COMPLETE
    ]
    wrong_span = [
        (name, "Problem: eczema" if name == "medication" else text)
        for name, text in COMPLETE
    ]

    for items in (wrong_class, wrong_span):
        check = evaluate_generative_omissions(
            "generate_text", [OmissionCase(_extraction(items), TRUTH)], POLICIES
        )
        assert (check.passed, check.reason) == (False, "mandatory_class_omitted")


def test_omission_abstaining_output_omits_every_truth_item():
    abstained = build_grounded_generation(
        GroundingSource.for_text(EXTRACT_SOURCE),
        [ClaimDraft(text=f"{SENTINEL} uncited")],
        capability="generate_text",
        regulatory_tier="assistive_review",
    )

    check = evaluate_generative_omissions(
        "generate_text", [OmissionCase(abstained.to_json(), TRUTH)], POLICIES
    )

    assert (check.passed, check.reason) == (False, "mandatory_class_omitted")
    assert check.details["omitted_count"] == 5
    assert check.details["abstained_case_count"] == 1


def test_omission_gate_fails_closed_on_missing_or_invalid_inputs():
    envelope = _extraction(COMPLETE)
    cases = [OmissionCase(envelope, TRUTH)]

    assert evaluate_generative_omissions(
        "generate_text", [OmissionCase(envelope)], POLICIES
    ).reason == ("missing_evidence")
    assert evaluate_generative_omissions("generate_text", [], POLICIES).reason == (
        "missing_evidence"
    )
    assert evaluate_generative_omissions(
        "generate_text", cases, POLICIES[:2]
    ).reason == ("class_unconfigured")
    assert evaluate_generative_omissions("brief", cases, POLICIES).reason == (
        "capability_mismatch"
    )
    bad_envelope = [OmissionCase({"schema_version": 1}, TRUTH)]
    assert evaluate_generative_omissions(
        "generate_text", bad_envelope, POLICIES
    ).reason == ("envelope_invalid")
    for bad_cases, bad_policies, reason in (
        ("cases", POLICIES, "input_invalid"),
        ([envelope], POLICIES, "input_invalid"),
        (cases, [{"class_name": "medication"}], "input_invalid"),
        (
            cases,
            [OmissionClassPolicy("x", omission_limit=1, mandatory=True)],
            "policy_invalid",
        ),
        (cases, [*POLICIES, POLICIES[0]], "policy_invalid"),
        (cases, [OmissionClassPolicy("Medication")], "policy_invalid"),
    ):
        check = evaluate_generative_omissions("generate_text", bad_cases, bad_policies)
        assert (check.passed, check.reason) == (False, reason)
    with pytest.raises(ValueError):
        OmissionTruth("medication", 3)
    with pytest.raises(ValueError):
        OmissionTruth("medication", 5, 5)
    with pytest.raises(ValueError):
        OmissionTruth("Medication")


def test_omission_and_citation_checks_run_together_per_capability():
    envelope = _extraction(COMPLETE)
    cases = [OmissionCase(envelope, TRUTH)]

    integrity, support, omission = evaluate_generative_gate(
        "generate_text",
        cases,
        _adjudicate([envelope]),
        POLICIES,
        sources=[EXTRACT_SOURCE],
    )

    assert [check.gate for check in (integrity, support, omission)] == [
        "citation_span_integrity",
        "citation_support",
        "omission_budget",
    ]
    assert integrity.passed and support.passed and omission.passed
    _, missing, _ = evaluate_generative_gate("generate_text", cases, None, POLICIES)
    assert (missing.passed, missing.reason) == (False, "missing_adjudication")


def _quantized_inputs():
    reference = _pair()
    quantized = (
        _envelope(SOURCES[0], ("takes aspirin daily.",)),
        _envelope(SOURCES[1], ("Metformin was started.",)),
    )
    return reference, quantized


def test_quantized_equal_metrics_pass():
    reference, quantized = _quantized_inputs()

    check = evaluate_quantized_citation_delta(
        "generate_text",
        reference,
        quantized,
        _adjudicate(reference),
        _adjudicate(quantized),
        format_name="int8",
        sources=SOURCES,
    )

    assert (check.gate, check.passed, check.reason) == (
        "quantized_citation_delta",
        True,
        "ok",
    )
    assert check.details["support_rate_drop"] == 0.0
    assert check.details["limit"] == 0.005
    assert check.details["new_span_integrity_failure_count"] == 0
    serialized = _assert_value_free(check)
    assert "takes aspirin" not in serialized


def test_quantized_one_new_span_integrity_failure_fails():
    reference, quantized = _quantized_inputs()
    broken = quantized[0].to_dict()
    broken["claims"][0]["evidence"][0]["ref"]["location"]["end"] = len(SOURCES[0]) + 1

    check = evaluate_quantized_citation_delta(
        "generate_text",
        reference,
        [broken, quantized[1]],
        _adjudicate(reference),
        _adjudicate(quantized[1:]),
        format_name="int4",
    )

    assert (check.passed, check.reason) == (False, "new_span_integrity_failure")
    assert check.details["new_span_integrity_failure_count"] == 1
    assert check.details["quantized_invalid_reasons"]["reference_out_of_bounds"] == 1
    assert check.details["reference_invalid_envelope_count"] == 0


def test_quantized_failure_already_in_the_reference_is_not_new():
    reference, quantized = _quantized_inputs()
    broken_ref = reference[0].to_dict()
    broken_ref["claims"][0]["evidence"][0]["ref"]["location"]["end"] = 999
    broken_quant = quantized[0].to_dict()
    broken_quant["claims"][0]["evidence"][0]["ref"]["location"]["end"] = 999

    check = evaluate_quantized_citation_delta(
        "generate_text",
        [broken_ref, reference[1]],
        [broken_quant, quantized[1]],
        _adjudicate(reference[1:]),
        _adjudicate(quantized[1:]),
        format_name="int8",
    )

    assert check.details["new_span_integrity_failure_count"] == 0
    assert (check.passed, check.reason) == (True, "ok")


def test_quantized_mismatched_input_sets_are_refused():
    reference, quantized = _quantized_inputs()
    adjudications = (_adjudicate(reference), _adjudicate(quantized))
    other_source = _envelope(SOURCES[0], ("Walks every day.",))

    for left, right in (
        (reference, quantized[:1]),
        (reference, tuple(reversed(quantized))),
        (reference, (quantized[0], other_source)),
        (reference, (quantized[0], "not json")),
        (reference, (quantized[0], {"source": "missing"})),
    ):
        check = evaluate_quantized_citation_delta(
            "generate_text", left, right, *adjudications, format_name="int8"
        )
        assert (check.passed, check.reason) == (False, "input_mismatch")
    empty = evaluate_quantized_citation_delta(
        "generate_text", [], [], None, None, format_name="int8"
    )
    assert (empty.passed, empty.reason) == (False, "missing_evidence")
    bad = evaluate_quantized_citation_delta(
        "generate_text", "envelopes", quantized, None, None, format_name="int8"
    )
    assert (bad.passed, bad.reason) == (False, "input_invalid")


def _many(count):
    source = " ".join(f"Finding {index:03d} noted." for index in range(count))
    return _envelope(source, [f"Finding {index:03d} noted." for index in range(count)])


def test_quantized_support_drop_is_held_to_the_per_format_limit():
    envelope = _many(200)
    reference = _adjudicate([envelope])
    dropped = _adjudicate([envelope], overrides={0: "unclear"})

    def run(format_name, **extra):
        return evaluate_quantized_citation_delta(
            "generate_text",
            [envelope],
            [envelope],
            reference,
            dropped,
            format_name=format_name,
            **extra,
        )

    int8, int4 = run("int8"), run("mlx-4bit")
    assert int8.details["support_rate_drop"] == pytest.approx(0.005)
    assert (int8.passed, int8.reason) == (False, "support_rate_drop_exceeded")
    assert (int4.passed, int4.reason) == (True, "ok")
    assert int4.details["limit"] == 0.010
    tighter = run("int4", limit=0.004)
    assert (tighter.passed, tighter.reason) == (False, "support_rate_drop_exceeded")


def test_quantized_format_and_limit_are_validated():
    reference, quantized = _quantized_inputs()
    args = (
        "generate_text",
        reference,
        quantized,
        _adjudicate(reference),
        _adjudicate(quantized),
    )

    fp16 = evaluate_quantized_citation_delta(*args, format_name="fp16")
    assert (fp16.passed, fp16.reason) == (False, "format_not_quantized")
    explicit = evaluate_quantized_citation_delta(*args, format_name="fp16", limit=0.01)
    assert (explicit.passed, explicit.reason) == (True, "ok")
    for name, limit, reason in (
        ("int8", 0.02, "limit_invalid"),
        ("int8", 0.0, "limit_invalid"),
        ("int8", float("nan"), "limit_invalid"),
        ("int8 build", None, "format_invalid"),
        (f"{SENTINEL} int8", None, "format_invalid"),
    ):
        check = evaluate_quantized_citation_delta(*args, format_name=name, limit=limit)
        assert (check.passed, check.reason) == (False, reason)


def test_quantized_variant_without_scored_adjudication_is_refused():
    reference, quantized = _quantized_inputs()

    missing = evaluate_quantized_citation_delta(
        "generate_text",
        reference,
        quantized,
        _adjudicate(reference),
        None,
        format_name="int8",
    )
    partial = evaluate_quantized_citation_delta(
        "generate_text",
        reference,
        quantized,
        _adjudicate(reference)[:-1],
        _adjudicate(quantized),
        format_name="int8",
    )

    assert (missing.passed, missing.reason) == (False, "quantized_unscored")
    assert missing.details["quantized_support_reason"] == "missing_adjudication"
    assert (partial.passed, partial.reason) == (False, "reference_unscored")
