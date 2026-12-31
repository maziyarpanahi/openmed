"""Offline checks that VLM drafts need a matching qualification report."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from openmed.eval.vlm_qualification import (
    VLMCaseKind,
    VLMQualificationProfile,
    VLMTaskFamily,
    run_vlm_qualification,
)
from openmed.multimodal.abstention import AbstentionReason, AbstentionStage
from openmed.multimodal.vision.providers.base import (
    RuntimeBackend,
    VLMContractError,
)
from openmed.multimodal.vision.providers.qualification import (
    AdmittedVLMResult,
    QualificationOptOut,
    QualificationOptOutPurpose,
    VLMAdmission,
    VLMTask,
    VLMTaskTier,
    run_qualified_vlm,
)
from tests.unit.eval import test_vlm_qualification as fixtures

CANARY = fixtures.CANARY
REFERENCE = hashlib.sha256(b"synthetic protocol reference").hexdigest()
PHOTO = VLMTaskFamily.PHOTO_QA
CXR = VLMTaskFamily.CXR_REPORT_ASSIST


def _photo_qa_report():
    """Qualify the scripted provider on a profile covering only ``photo_qa``."""
    data = json.loads(fixtures.RUNNER.read_text(encoding="utf-8"))
    data["families"] = {
        "photo_qa": {
            "scoring": "normalized_exact",
            "cases": {"accuracy": 4, "identifier": 1, "invalid_input": 1},
            "gates": {
                "accuracy_min": 0.75,
                "identifier_leaks_max": 0,
                "invalid_input_abstention_min": 1.0,
                "repeat_parity_min": 1.0,
            },
        }
    }
    cases = fixtures._cases()
    photo = [case for case in cases if case.family is PHOTO]
    identifier = next(c for c in cases if c.kind is VLMCaseKind.IDENTIFIER)
    invalid = next(c for c in cases if c.kind is VLMCaseKind.INVALID_INPUT)
    report = run_vlm_qualification(
        fixtures.ScriptedProvider(),
        VLMQualificationProfile.from_dict(data),
        [*photo, replace(identifier, family=PHOTO), replace(invalid, family=PHOTO)],
    )
    assert report.qualified and report.families == (PHOTO,)
    return report


def _request():
    return fixtures._request(0, fixtures._prompt("Name colour 0."))


def _qualification(admitted):
    return json.loads(admitted.to_json())["qualification"]


def test_medical_device_task_without_report_abstains_before_inference():
    provider = fixtures.ScriptedProvider()
    admitted = run_qualified_vlm(
        provider, _request(), task=VLMTask(CXR, VLMTaskTier.MEDICAL_DEVICE)
    )

    assert not provider.calls
    assert type(admitted) is AdmittedVLMResult
    assert admitted.abstention.stage is AbstentionStage.INFERENCE
    assert admitted.abstention.reason is AbstentionReason.PROVIDER_UNQUALIFIED
    assert admitted.admission.admitted is False
    payload = json.loads(admitted.to_json())
    assert payload["abstention"] == {
        "schema_version": 3,
        "stage": "inference",
        "reason": "provider_unqualified",
    }
    assert payload["output_digest"] is None and payload["output_tokens"] == 0
    assert payload["review_required"] is True
    assert payload["model_digest"] == provider.metadata.model_digest
    assert payload["qualification"] == {
        "schema_version": "openmed.vlm.admission.v1",
        "family": "cxr_report_assist",
        "tier": "medical_device",
        "status": "unqualified",
        "admitted": False,
        "reason": "report_missing",
        "report_digest": None,
        "profile_digest": None,
        "opt_out": None,
    }
    with pytest.raises(VLMContractError):
        admitted.reviewed_text(reviewer_confirmed=True)


def test_photo_qa_report_does_not_admit_cxr_report_assist(
    acknowledged_clinician_review,
):
    report = _photo_qa_report()
    provider = fixtures.ScriptedProvider()

    withheld = run_qualified_vlm(
        provider,
        _request(),
        task=VLMTask(CXR, VLMTaskTier.BORDERLINE),
        report=report,
    )
    assert not provider.calls
    assert withheld.abstention.reason is AbstentionReason.PROVIDER_UNQUALIFIED
    assert _qualification(withheld)["reason"] == "family_not_covered"
    assert _qualification(withheld)["report_digest"] == report.digest

    admitted = run_qualified_vlm(
        provider,
        _request(),
        task=VLMTask(PHOTO, VLMTaskTier.MEDICAL_DEVICE),
        report=report,
    )
    assert sum(provider.calls.values()) == 1
    assert admitted.abstention is None
    assert admitted.reviewed_text(reviewer_confirmed=True) == " RED "
    assert _qualification(admitted) == {
        "schema_version": "openmed.vlm.admission.v1",
        "family": "photo_qa",
        "tier": "medical_device",
        "status": "qualified",
        "admitted": True,
        "reason": None,
        "report_digest": report.digest,
        "profile_digest": report.profile_digest,
        "opt_out": None,
    }


def test_explicit_opt_out_is_recorded_in_result_metadata():
    provider = fixtures.ScriptedProvider()
    admitted = run_qualified_vlm(
        provider,
        _request(),
        task=VLMTask(PHOTO, VLMTaskTier.WELLNESS),
        opt_out=QualificationOptOut(
            QualificationOptOutPurpose.WELLNESS, reference_digest=REFERENCE
        ),
    )

    assert sum(provider.calls.values()) == 1
    assert admitted.abstention is None
    assert _qualification(admitted) == {
        "schema_version": "openmed.vlm.admission.v1",
        "family": "photo_qa",
        "tier": "wellness",
        "status": "opted_out",
        "admitted": True,
        "reason": "report_missing",
        "report_digest": None,
        "profile_digest": None,
        "opt_out": {"purpose": "wellness", "reference_digest": REFERENCE},
    }


@pytest.mark.parametrize(
    ("tier", "purpose", "admitted"),
    [
        (VLMTaskTier.WELLNESS, QualificationOptOutPurpose.WELLNESS, True),
        (VLMTaskTier.WELLNESS, QualificationOptOutPurpose.RESEARCH, True),
        (VLMTaskTier.BORDERLINE, QualificationOptOutPurpose.RESEARCH, True),
        (VLMTaskTier.BORDERLINE, QualificationOptOutPurpose.WELLNESS, False),
        (VLMTaskTier.MEDICAL_DEVICE, QualificationOptOutPurpose.RESEARCH, False),
        (VLMTaskTier.MEDICAL_DEVICE, QualificationOptOutPurpose.WELLNESS, False),
    ],
)
def test_opt_outs_are_limited_by_tier(tier, purpose, admitted):
    provider = fixtures.ScriptedProvider()
    result = run_qualified_vlm(
        provider,
        _request(),
        task=VLMTask(PHOTO, tier),
        opt_out=QualificationOptOut(purpose),
    )

    assert result.admission.admitted is admitted
    assert bool(provider.calls) is admitted
    qualification = _qualification(result)
    if admitted:
        assert qualification["status"] == "opted_out"
        assert qualification["opt_out"]["purpose"] == purpose.value
    else:
        assert result.abstention.reason is AbstentionReason.PROVIDER_UNQUALIFIED
        assert qualification["reason"] == "opt_out_not_permitted"
        assert qualification["opt_out"] is None


@pytest.mark.parametrize("tier", list(VLMTaskTier))
def test_every_tier_needs_a_report_or_an_opt_out(tier):
    provider = fixtures.ScriptedProvider()
    result = run_qualified_vlm(provider, _request(), task=VLMTask(PHOTO, tier))

    assert not provider.calls
    assert result.abstention.reason is AbstentionReason.PROVIDER_UNQUALIFIED
    assert _qualification(result)["reason"] == "report_missing"


def test_reports_for_other_providers_or_failed_runs_are_refused(
    acknowledged_clinician_review,
):
    report = fixtures._run()
    task = VLMTask(VLMTaskFamily.DOCUMENT, VLMTaskTier.BORDERLINE)
    metadata = fixtures.ScriptedProvider().metadata
    others = {
        "model_digest_mismatch": replace(metadata, model_digest="c" * 64),
        "preprocessing_digest_mismatch": replace(
            metadata, preprocessing_digest="d" * 64
        ),
        "backend_mismatch": replace(metadata, backend=RuntimeBackend.MLX),
    }
    for reason, other in others.items():
        provider = fixtures.ScriptedProvider(metadata=other)
        result = run_qualified_vlm(provider, _request(), task=task, report=report)
        assert not provider.calls
        assert _qualification(result)["reason"] == reason

    failing = fixtures._run(
        fixtures.ScriptedProvider({fixtures._prompt("Describe blank 0."): "described"})
    )
    provider = fixtures.ScriptedProvider()
    result = run_qualified_vlm(provider, _request(), task=task, report=failing)
    assert not provider.calls
    assert _qualification(result)["reason"] == "report_not_qualified"

    for forged in (report.to_dict(), report.to_json(), object()):
        result = run_qualified_vlm(provider, _request(), task=task, report=forged)
        assert _qualification(result) == {
            **_qualification(result),
            "reason": "report_invalid",
            "report_digest": None,
        }
    assert not provider.calls


def test_a_valid_report_takes_precedence_over_an_opt_out(
    acknowledged_clinician_review,
):
    report = fixtures._run()
    result = run_qualified_vlm(
        fixtures.ScriptedProvider(),
        _request(),
        task=VLMTask(PHOTO, VLMTaskTier.WELLNESS),
        report=report,
        opt_out=QualificationOptOut(QualificationOptOutPurpose.RESEARCH),
    )

    assert _qualification(result)["status"] == "qualified"
    assert _qualification(result)["opt_out"] is None


def test_admission_metadata_is_value_free(acknowledged_clinician_review):
    canary = fixtures._request(0, f"{CANARY} prompt")
    provider = fixtures.ScriptedProvider({f"{CANARY} prompt": f"{CANARY} draft"})
    opted = run_qualified_vlm(
        provider,
        canary,
        task=VLMTask(PHOTO, VLMTaskTier.WELLNESS),
        opt_out=QualificationOptOut(QualificationOptOutPurpose.RESEARCH),
    )
    withheld = run_qualified_vlm(
        provider, canary, task=VLMTask(CXR, VLMTaskTier.MEDICAL_DEVICE)
    )

    for result in (opted, withheld):
        assert CANARY not in result.to_json()
        assert CANARY not in repr(result.admission)
    assert opted.reviewed_text(reviewer_confirmed=True) == f"{CANARY} draft"


def test_an_admitted_provider_result_is_still_validated():
    class Broken(fixtures.ScriptedProvider):
        def infer(self, request):
            result = super().infer(request)
            return replace(result, request_digest="0" * 64)

    with pytest.raises(VLMContractError) as caught:
        run_qualified_vlm(
            Broken(),
            _request(),
            task=VLMTask(PHOTO, VLMTaskTier.WELLNESS),
            opt_out=QualificationOptOut(QualificationOptOutPurpose.WELLNESS),
        )
    assert CANARY not in str(caught.value)


def test_malformed_admission_inputs_are_refused():
    provider = fixtures.ScriptedProvider()
    task = VLMTask(PHOTO, VLMTaskTier.WELLNESS)
    with pytest.raises(VLMContractError):
        run_qualified_vlm(provider, "request", task=task)
    with pytest.raises(VLMContractError):
        run_qualified_vlm(provider, _request(), task=(PHOTO, "wellness"))
    with pytest.raises(VLMContractError):
        run_qualified_vlm(provider, _request(), task=task, opt_out="research")

    class NoMetadata:
        @property
        def metadata(self):
            raise RuntimeError(CANARY)

    with pytest.raises(VLMContractError) as caught:
        run_qualified_vlm(NoMetadata(), _request(), task=task)
    assert CANARY not in str(caught.value) and caught.value.__cause__ is None
    for bad in (
        lambda: VLMTask("photo_qa", VLMTaskTier.WELLNESS),
        lambda: VLMTask(PHOTO, "wellness"),
        lambda: QualificationOptOut("research"),
        lambda: QualificationOptOut(
            QualificationOptOutPurpose.RESEARCH, reference_digest="ABC"
        ),
        lambda: VLMAdmission(
            PHOTO, VLMTaskTier.WELLNESS, status="qualified", reason="x"
        ),
        lambda: VLMAdmission(
            PHOTO, VLMTaskTier.WELLNESS, status="opted_out", reason="x"
        ),
        lambda: VLMAdmission(PHOTO, VLMTaskTier.WELLNESS, status="approved"),
    ):
        with pytest.raises(VLMContractError):
            bad()
    assert not provider.calls
