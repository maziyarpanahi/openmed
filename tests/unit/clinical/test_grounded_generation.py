"""Synthetic offline tests for the grounded-generation envelope and adapters."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from openmed.clinical.brief import build_clinical_brief
from openmed.clinical.grounded_generation import (
    GROUNDED_GENERATION_ERROR_CODES,
    WITHHELD_REASONS,
    GroundedClaim,
    GroundedEvidence,
    GroundedGeneration,
    GroundedGenerationError,
    GroundingSource,
    grounded_from_brief_generation,
    grounded_from_maple_result,
    grounded_from_vlm_result,
    image_region_evidence,
    locator_for_digest,
    text_span_evidence,
)
from openmed.clinical.summarize_backends import (
    BriefGeneratedClaim,
    BriefGenerationEvidence,
    BriefGenerationResult,
)
from openmed.core.disclaimer import OpenMedDisclaimer, notice_catalog
from openmed.core.intended_use import RegulatoryTier
from openmed.core.schemas import load_packaged_schema
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.mlx.maple import parse_maple_task_response
from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)
from openmed.multimodal.vision.providers.base import (
    ImageInput,
    ImageRegion,
    LocalProviderMetadata,
    Prompt,
    RuntimeBackend,
    RuntimeMetadata,
    VisualEvidence,
    VLMRequest,
    VLMResult,
)
from tests.unit.clinical.test_brief import SENTENCES, fixture_context
from tests.unit.clinical.test_brief_bindings import (
    PARAPHRASES,
    SyntheticBoundGenerator,
)

SENTINEL = "SYNTHETIC-SENTINEL-Kestrel-4471"
SOURCE = f"Synthetic note. {SENTINEL} reports daily aspirin use."
CLAIM = f"{SENTINEL} uses aspirin daily."


def _schema_validator() -> Draft202012Validator:
    schema = load_packaged_schema(
        "openmed/core/schemas/json/grounded_generation.schema.json"
    )
    evidence_ref = load_packaged_schema(
        "openmed/core/schemas/json/evidence_ref.schema.json"
    )
    registry = Registry().with_resource(
        evidence_ref["$id"], Resource.from_contents(evidence_ref)
    )
    return Draft202012Validator(schema, registry=registry)


def _text_envelope(**overrides):
    source = GroundingSource.for_text(SOURCE)
    start = SOURCE.index(SENTINEL)
    evidence = text_span_evidence(SOURCE, start, len(SOURCE) - 1, source=source)
    values = {
        "capability": "generate_text",
        "regulatory_tier": RegulatoryTier.ASSISTIVE_REVIEW,
        "source": source,
        "claims": (GroundedClaim(text=CLAIM, evidence=(evidence,)),),
    }
    values.update(overrides)
    return GroundedGeneration(**values)


def _vlm_request(text: str = SENTINEL) -> VLMRequest:
    image = ImageInput(data=text.encode(), media_type="image/png", width=8, height=6)
    region = ImageRegion(image_digest=image.digest, x0=1, y0=0, x1=8, y1=6)
    return VLMRequest(image=image, prompt=Prompt(text=text), regions=(region,))


def _vlm_result(request: VLMRequest, *, text=SENTINEL, evidence=None, **extra):
    metadata = LocalProviderMetadata(
        backend=RuntimeBackend.SYNTHETIC,
        model_digest="a" * 64,
        preprocessing_digest="b" * 64,
    )
    if evidence is None:
        evidence = (VisualEvidence(region=request.regions[0], start=0, end=len(text)),)
    return VLMResult(
        request_digest=request.digest,
        runtime=RuntimeMetadata(
            provider=metadata,
            duration_ms=0,
            output_tokens=0 if extra.get("abstention") else 1,
        ),
        text=text,
        evidence=evidence,
        **extra,
    )


def _assert_value_free(envelope: GroundedGeneration, *texts: str) -> dict:
    serialized = envelope.to_json()
    for text in texts:
        assert text not in serialized
    payload = json.loads(serialized)
    _schema_validator().validate(payload)
    parsed = GroundedGeneration.from_json(serialized)
    assert parsed.to_json() == serialized
    assert all(claim.text is None for claim in parsed.claims)
    assert parsed.envelope_digest == envelope.envelope_digest
    return payload


def test_brief_adapter_builds_envelope_from_bound_brief_fixture():
    result, context = fixture_context()
    backend = SyntheticBoundGenerator()
    brief = build_clinical_brief(result, context=context, model=backend)
    assert brief.refusal_reason is None

    envelope = grounded_from_brief_generation(
        backend.output, backend.seen, result.deidentified_text
    )

    assert envelope.capability == "brief"
    assert envelope.regulatory_tier is RegulatoryTier.ASSISTIVE_REVIEW
    assert envelope.notice == OpenMedDisclaimer.for_tier("assistive_review")
    assert envelope.review_required is True
    assert envelope.abstention is None and envelope.withheld_total == 0
    assert [claim.text for claim in envelope.claims] == list(PARAPHRASES)
    for claim, sentence in zip(envelope.claims, SENTENCES):
        (evidence,) = claim.evidence
        assert claim.support == "unverified"
        assert result.deidentified_text[evidence.start : evidence.end] == sentence
    payload = _assert_value_free(envelope, *SENTENCES, *PARAPHRASES)
    assert payload["source"]["length"] == len(result.deidentified_text)
    assert "synthetic:ref-" not in envelope.to_json()


def test_brief_adapter_refuses_unknown_and_mismatched_references():
    text = " ".join(SENTENCES)
    evidence = (BriefGenerationEvidence("ref-a", SENTENCES[0], 0, len(SENTENCES[0])),)
    unknown = BriefGenerationResult((BriefGeneratedClaim(PARAPHRASES[0], ("x",)),))
    with pytest.raises(GroundedGenerationError, match="reference_unknown"):
        grounded_from_brief_generation(unknown, evidence, text)
    shifted = (BriefGenerationEvidence("x", SENTENCES[0], 1, len(SENTENCES[0]) + 1),)
    with pytest.raises(GroundedGenerationError, match="reference_mismatch"):
        grounded_from_brief_generation(unknown, shifted, text)
    past_end = (BriefGenerationEvidence("x", SENTENCES[0], 0, len(text) + 4),)
    with pytest.raises(GroundedGenerationError, match="reference_out_of_bounds"):
        grounded_from_brief_generation(unknown, past_end, text)
    with pytest.raises(GroundedGenerationError, match="adapter_input_invalid"):
        grounded_from_brief_generation(BriefGenerationResult(()), evidence, text)


def test_maple_reasoning_fixture_builds_envelope_with_maple_notice():
    source = "[NAME] takes aspirin daily."
    response = (
        "private analysis that is ignored</think>\n"
        '{"answer":"The note reports daily aspirin use.",'
        '"uncertainties":["Dose is not documented."],'
        '"evidence":[{"start":13,"end":26,"text":"aspirin daily"}]}'
    )
    result = parse_maple_task_response("reasoning", response, source)

    envelope = grounded_from_maple_result(result, source)

    assert envelope.capability == "generate_text"
    assert envelope.regulatory_tier is RegulatoryTier.ASSISTIVE_REVIEW
    assert envelope.notice is notice_catalog()["openmed.maple"]
    (claim,) = envelope.claims
    assert claim.text == "The note reports daily aspirin use."
    assert [(e.start, e.end) for e in claim.evidence] == [(13, 26)]
    _assert_value_free(envelope, source, "aspirin", "Dose is not documented.")


def test_maple_entities_fixture_releases_classed_self_cited_claims():
    source = "Takes metformin daily."
    result = parse_maple_task_response(
        "entities",
        '{"spans":[{"start":0,"end":1,"label":"MEDICATION","text":"metformin"}]}',
        source,
    )

    envelope = grounded_from_maple_result(result, source)

    (claim,) = envelope.claims
    assert claim.claim_class == "medication"
    assert claim.text == "metformin"
    assert (claim.evidence[0].start, claim.evidence[0].end) == (6, 15)
    payload = _assert_value_free(envelope, "metformin")
    assert payload["claims"][0]["claim_class"] == "medication"


def test_maple_answer_without_evidence_abstains_and_pii_is_refused():
    source = "Synthetic note without support."
    result = parse_maple_task_response(
        "summarize",
        '{"answer":"Unsupported sentence.","uncertainties":[],"evidence":[]}',
        source,
    )

    envelope = grounded_from_maple_result(result, source)

    assert envelope.claims == ()
    assert envelope.abstention == AbstentionRecord(
        stage=AbstentionStage.POST_PROCESS,
        reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
    )
    assert envelope.withheld["uncited"] == 1 and envelope.withheld_total == 1
    payload = _assert_value_free(envelope, "Unsupported sentence.")
    assert payload["abstention"]["reason"] == "insufficient_evidence"
    pii = parse_maple_task_response("pii", '{"spans":[]}', source)
    with pytest.raises(GroundedGenerationError, match="task_not_supported"):
        grounded_from_maple_result(pii, source)


def test_vlm_fixture_builds_image_envelope_with_visual_notice():
    request = _vlm_request()
    result = _vlm_result(request)

    envelope = grounded_from_vlm_result(result, request)

    assert envelope.capability == "visual_qa"
    assert envelope.regulatory_tier is RegulatoryTier.RESTRICTED
    assert envelope.notice.notice_id == "openmed.multimodal.visual_description.v1"
    assert envelope.source.kind == "image"
    assert envelope.source.digest == f"sha256:{request.image.digest}"
    (claim,) = envelope.claims
    (evidence,) = claim.evidence
    assert evidence.box == (1, 0, 8, 6)
    assert evidence.ref.kind == "digest" and evidence.ref.media_type == "image/png"
    payload = _assert_value_free(envelope, SENTINEL)
    assert payload["claims"][0]["evidence"][0]["box"] == [1, 0, 8, 6]


def test_vlm_abstention_passes_through_and_unlinked_draft_abstains():
    request = _vlm_request()
    abstention = AbstentionRecord(
        stage=AbstentionStage.INFERENCE, reason=AbstentionReason.LOW_QUALITY
    )
    abstained = grounded_from_vlm_result(
        _vlm_result(request, text="", evidence=(), abstention=abstention), request
    )
    assert abstained.abstention == abstention and abstained.withheld_total == 0

    unlinked = grounded_from_vlm_result(_vlm_result(request, evidence=()), request)
    assert unlinked.abstention.reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    assert unlinked.withheld["uncited"] == 1
    _assert_value_free(unlinked, SENTINEL)

    with pytest.raises(GroundedGenerationError, match="request_mismatch"):
        grounded_from_vlm_result(_vlm_result(request), _vlm_request("other"))


def test_to_json_holds_no_claim_or_source_text():
    envelope = _text_envelope()

    payload = _assert_value_free(envelope, SENTINEL, CLAIM, SOURCE, "aspirin")

    assert set(payload) == {
        "capability",
        "claims",
        "notice",
        "regulatory_tier",
        "review_required",
        "schema_version",
        "source",
        "verification",
        "withheld",
    }
    assert payload["withheld"] == dict.fromkeys(WITHHELD_REASONS, 0)
    assert SENTINEL not in repr(envelope)
    ref = payload["claims"][0]["evidence"][0]["ref"]
    assert ref["locator"] == locator_for_digest(payload["source"]["digest"])
    assert EvidenceRef.from_dict(ref).location["start"] == SOURCE.index(SENTINEL)


def test_reference_past_end_of_source_is_rejected():
    longer = SOURCE + " More synthetic text."
    beyond = text_span_evidence(longer, 0, len(longer))
    shorter = replace(
        GroundingSource.for_text(longer), length=len(SOURCE)
    )  # same digest, shorter declared length
    with pytest.raises(GroundedGenerationError, match="reference_out_of_bounds"):
        GroundedGeneration(
            capability="generate_text",
            regulatory_tier="assistive_review",
            source=shorter,
            claims=(GroundedClaim(text=CLAIM, evidence=(beyond,)),),
        )
    with pytest.raises(GroundedGenerationError, match="reference_out_of_bounds"):
        text_span_evidence(SOURCE, 0, len(SOURCE) + 1)
    image = GroundingSource.for_image(
        "c" * 64, width=4, height=4, media_type="image/png"
    )
    with pytest.raises(GroundedGenerationError, match="reference_out_of_bounds"):
        image_region_evidence(image, (0, 0, 5, 4))


def test_envelope_without_regulatory_tier_cannot_be_constructed():
    source = GroundingSource.for_text(SOURCE)
    claim = _text_envelope().claims
    with pytest.raises(TypeError):
        GroundedGeneration(capability="generate_text", source=source, claims=claim)
    with pytest.raises(GroundedGenerationError, match="regulatory_tier_missing"):
        _text_envelope(regulatory_tier=None)
    with pytest.raises(GroundedGenerationError, match="regulatory_tier_invalid"):
        _text_envelope(regulatory_tier="unreviewed")
    with pytest.raises(GroundedGenerationError, match="regulatory_tier_missing"):
        grounded_from_maple_result(
            parse_maple_task_response(
                "entities",
                '{"spans":[{"label":"MEDICATION","text":"aspirin"}]}',
                SOURCE,
            ),
            SOURCE,
            capability="unreviewed_capability",
        )
    payload = json.loads(_text_envelope().to_json())
    del payload["regulatory_tier"]
    with pytest.raises(GroundedGenerationError, match="field_missing"):
        GroundedGeneration.from_dict(payload)


def test_envelope_invariants_fail_closed_with_value_free_codes():
    source = GroundingSource.for_text(SOURCE)
    other = text_span_evidence(SENTINEL + " other document", 0, len(SENTINEL))
    abstention = AbstentionRecord(
        stage=AbstentionStage.POST_PROCESS,
        reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
    )
    cases = {
        "abstention_required": {"claims": ()},
        "abstention_with_claims": {"abstention": abstention},
        "reference_foreign_source": {
            "claims": (GroundedClaim(text=CLAIM, evidence=(other,)),)
        },
        "review_required": {"review_required": False},
        "support_invalid": {"verification": "local_nli"},
        "verification_invalid": {"verification": "remote"},
        "notice_invalid": {"notice": OpenMedDisclaimer.for_tier("restricted")},
        "withheld_invalid": {"withheld": {"free_text": 1}},
        "capability_invalid": {"capability": "Free Text"},
        "schema_version_unsupported": {"schema_version": 2},
    }
    for code, overrides in cases.items():
        with pytest.raises(GroundedGenerationError) as caught:
            _text_envelope(source=source, **overrides)
        assert caught.value.reason_code == code
        assert SENTINEL not in str(caught.value)
    with pytest.raises(GroundedGenerationError, match="claim_unbound"):
        GroundedClaim(text=CLAIM, evidence=())
    with pytest.raises(GroundedGenerationError, match="claim_digest_mismatch"):
        GroundedClaim(
            text=CLAIM,
            evidence=_text_envelope().claims[0].evidence,
            claim_digest="sha256:" + "0" * 64,
        )
    image = GroundingSource.for_image(
        source.digest, width=4, height=4, media_type="image/png"
    )
    with pytest.raises(GroundedGenerationError, match="reference_kind_mismatch"):
        _text_envelope(source=image)


def test_withheld_counts_are_normalized_and_duplicate_evidence_is_dropped():
    evidence = _text_envelope().claims[0].evidence[0]
    envelope = _text_envelope(
        claims=(GroundedClaim(text=CLAIM, evidence=(evidence, evidence)),),
        withheld={"uncited": 2},
    )
    assert envelope.claims[0].evidence == (evidence,)
    assert list(envelope.withheld) == list(WITHHELD_REASONS)
    assert envelope.withheld["uncited"] == 2 and envelope.withheld_total == 2


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param(lambda p: p.update(extra=1), id="unknown-field"),
        pytest.param(lambda p: p.update(abstention=None), id="null-optional"),
        pytest.param(lambda p: p["claims"][0].update(text="x"), id="claim-text"),
        pytest.param(lambda p: p["withheld"].pop("uncited"), id="withheld-shape"),
        pytest.param(
            lambda p: p["notice"].update(version_digest="sha256:" + "0" * 64),
            id="notice-version",
        ),
        pytest.param(lambda p: p["source"].update(width=4), id="source-shape"),
    ],
)
def test_from_dict_is_strict(mutation):
    payload = json.loads(_text_envelope().to_json())
    mutation(payload)
    with pytest.raises(GroundedGenerationError):
        GroundedGeneration.from_dict(payload)


def test_from_json_refuses_duplicate_keys_and_floats():
    text = _text_envelope().to_json()
    with pytest.raises(GroundedGenerationError, match="record_invalid"):
        GroundedGeneration.from_json(text[:-1] + ',"capability":"brief"}')
    with pytest.raises(GroundedGenerationError, match="record_invalid"):
        GroundedGeneration.from_json(
            text.replace('"schema_version":1', '"schema_version":1.0')
        )


def test_unknown_error_codes_fall_back():
    assert GroundedGenerationError("free text").reason_code == "envelope_invalid"
    assert "envelope_invalid" in GROUNDED_GENERATION_ERROR_CODES
    error = GroundedGenerationError("claim_unbound", "evidence")
    assert str(error) == "evidence: claim_unbound"
    assert isinstance(error, ValueError)


def test_evidence_records_validate_their_shape():
    source = GroundingSource.for_text(SOURCE)
    text_ref = text_span_evidence(SOURCE, 0, 4, source=source).ref
    with pytest.raises(GroundedGenerationError, match="evidence_invalid"):
        GroundedEvidence(text_ref, (0, 0, 1, 1))
    image = GroundingSource.for_image(
        "e" * 64, width=4, height=4, media_type="image/png"
    )
    with pytest.raises(GroundedGenerationError, match="evidence_invalid"):
        image_region_evidence(image, (2, 0, 1, 4))
    unlocated = EvidenceRef.for_text_span("sha256:" + "f" * 64, 0, 4)
    with pytest.raises(GroundedGenerationError, match="evidence_invalid"):
        GroundedEvidence(unlocated)


def _image_envelope() -> GroundedGeneration:
    image = GroundingSource.for_image(
        "a" * 64, width=8, height=6, media_type="image/png"
    )
    return GroundedGeneration(
        capability="visual_qa",
        regulatory_tier=RegulatoryTier.RESTRICTED,
        source=image,
        claims=(
            GroundedClaim(
                text=CLAIM, evidence=(image_region_evidence(image, (1, 0, 8, 6)),)
            ),
        ),
    )


def _abstained_envelope() -> GroundedGeneration:
    return GroundedGeneration(
        capability="generate_text",
        regulatory_tier=RegulatoryTier.ASSISTIVE_REVIEW,
        source=GroundingSource.for_text(SOURCE),
        withheld={"uncited": 1},
        abstention=AbstentionRecord(
            stage=AbstentionStage.POST_PROCESS,
            reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
        ),
    )


@pytest.mark.parametrize("value", [["openmed.maple"], {"id": "openmed.maple"}])
def test_from_json_refuses_non_string_notice_id_with_notice_invalid(value):
    payload = _text_envelope().to_dict()
    payload["notice"]["notice_id"] = value

    with pytest.raises(GroundedGenerationError) as caught:
        GroundedGeneration.from_json(json.dumps(payload))

    assert caught.value.reason_code == "notice_invalid"
    payload["notice"]["notice_id"] = _text_envelope().notice.notice_id
    payload["notice"]["version_digest"] = [value]
    with pytest.raises(GroundedGenerationError, match="notice_invalid"):
        GroundedGeneration.from_dict(payload)


@pytest.mark.parametrize("value", [["image/png"], {"type": "image/png"}])
def test_from_json_refuses_non_string_media_type_with_source_invalid(value):
    payload = _image_envelope().to_dict()
    payload["source"]["media_type"] = value

    with pytest.raises(GroundedGenerationError) as caught:
        GroundedGeneration.from_json(json.dumps(payload))

    assert (caught.value.reason_code, caught.value.field) == (
        "source_invalid",
        "media_type",
    )
    with pytest.raises(GroundedGenerationError, match="source_invalid"):
        GroundingSource(
            kind="image",
            digest="sha256:" + "a" * 64,
            width=8,
            height=6,
            media_type=value,
        )


def _member_paths(node, prefix=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield prefix + (key,)
            yield from _member_paths(value, prefix + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield prefix + (index,)
            yield from _member_paths(value, prefix + (index,))


@pytest.mark.parametrize(
    "envelope", [_text_envelope, _image_envelope, _abstained_envelope]
)
def test_from_dict_reports_reason_codes_for_wrongly_typed_members(envelope):
    base = envelope().to_dict()
    for path in _member_paths(base):
        for value in ([], {}, ["x"], {"x": 1}, 1.5, True, -1, "x", b"x"):
            payload = copy.deepcopy(base)
            target = payload
            for step in path[:-1]:
                target = target[step]
            target[path[-1]] = value
            try:
                GroundedGeneration.from_dict(payload)
            except GroundedGenerationError as error:
                assert error.reason_code in GROUNDED_GENERATION_ERROR_CODES
            except Exception as error:  # pragma: no cover - the regression
                pytest.fail(f"{'/'.join(map(str, path))}: {type(error).__name__}")
