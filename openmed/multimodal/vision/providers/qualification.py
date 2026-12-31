"""Qualification-gated admission for local vision-language providers.

Loading a provider does not qualify it. :func:`run_qualified_vlm` admits a
request only when the caller presents a qualification report that matches the
provider's current model and preprocessing digests and covers the task family,
or an explicit, recorded opt-out that the task's tier permits. Otherwise it
returns a ``provider_unqualified`` abstention without calling the provider.

Admission records hold controlled codes and digests only. A qualified provider
still produces drafts that require human review; admission never triggers a
clinical action.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Final

from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)
from openmed.multimodal.notices import NOTICE_CATALOG, MultimodalNotice, NoticeKind

from .base import (
    EdgeVLMProvider,
    LocalProviderMetadata,
    RuntimeMetadata,
    VLMContractError,
    VLMRequest,
    VLMResult,
    run_local_vlm,
)

if TYPE_CHECKING:
    from openmed.eval.vlm_qualification import VLMQualificationReport, VLMTaskFamily

__all__ = [
    "QUALIFICATION_ADMISSION_SCHEMA_VERSION",
    "AdmittedVLMResult",
    "QualificationOptOut",
    "QualificationOptOutPurpose",
    "VLMAdmission",
    "VLMTask",
    "VLMTaskTier",
    "run_qualified_vlm",
]

QUALIFICATION_ADMISSION_SCHEMA_VERSION: Final = "openmed.vlm.admission.v1"
_DIGEST_CHARACTERS: Final = frozenset("0123456789abcdef")


class VLMTaskTier(str, Enum):
    """Regulatory tier the caller assigns to a VLM task."""

    WELLNESS = "wellness"
    BORDERLINE = "borderline"
    MEDICAL_DEVICE = "medical_device"


class QualificationOptOutPurpose(str, Enum):
    """Purposes for which a task may run without a qualification report."""

    WELLNESS = "wellness"
    RESEARCH = "research"


_PERMITTED_OPT_OUTS: Final = {
    VLMTaskTier.WELLNESS: frozenset(QualificationOptOutPurpose),
    VLMTaskTier.BORDERLINE: frozenset({QualificationOptOutPurpose.RESEARCH}),
    VLMTaskTier.MEDICAL_DEVICE: frozenset(),
}


@dataclass(frozen=True, slots=True)
class VLMTask:
    """Task family and tier that a request is admitted for.

    Args:
        family: Qualification task family, such as ``photo_qa``.
        tier: Regulatory tier of the task.
    """

    family: VLMTaskFamily
    tier: VLMTaskTier

    def __post_init__(self) -> None:
        from openmed.eval.vlm_qualification import VLMTaskFamily

        if type(self.family) is not VLMTaskFamily or type(self.tier) is not VLMTaskTier:
            raise VLMContractError("VLM task is invalid")


@dataclass(frozen=True, slots=True)
class QualificationOptOut:
    """Explicit decision to run a task without a qualification report.

    Wellness-tier tasks accept a ``wellness`` or ``research`` opt-out and
    Borderline-tier tasks accept only ``research``. Medical Device-tier tasks
    accept none. Every opt-out is recorded in the result's admission metadata.

    Args:
        purpose: Why the report is waived.
        reference_digest: Optional SHA-256 of a site protocol or approval
            reference, recorded instead of the reference itself.
    """

    purpose: QualificationOptOutPurpose
    reference_digest: str | None = None

    def __post_init__(self) -> None:
        reference = self.reference_digest
        if type(self.purpose) is not QualificationOptOutPurpose or (
            reference is not None
            and (
                type(reference) is not str
                or len(reference) != 64
                or not set(reference) <= _DIGEST_CHARACTERS
            )
        ):
            raise VLMContractError("qualification opt-out is invalid")


@dataclass(frozen=True, slots=True)
class VLMAdmission:
    """Value-free record of how a request was admitted or withheld.

    Args:
        family: Task family requested.
        tier: Task tier requested.
        status: ``qualified``, ``opted_out`` or ``unqualified``.
        reason: ``None`` when a report admitted the request, otherwise why no
            report did: ``report_missing``, ``report_invalid``,
            ``model_digest_mismatch``, ``preprocessing_digest_mismatch``,
            ``backend_mismatch``, ``report_not_qualified`` or
            ``family_not_covered``; or ``opt_out_not_permitted`` when an
            opt-out was offered for a tier that does not accept it.
        report_digest: Digest of the presented report, when one was valid JSON.
        profile_digest: Digest of the profile that report ran.
        opt_out_purpose: Purpose of the opt-out that admitted the request.
        opt_out_reference_digest: Digest recorded with that opt-out.
    """

    family: VLMTaskFamily
    tier: VLMTaskTier
    status: str
    reason: str | None = None
    report_digest: str | None = None
    profile_digest: str | None = None
    opt_out_purpose: QualificationOptOutPurpose | None = None
    opt_out_reference_digest: str | None = None

    def __post_init__(self) -> None:
        from openmed.eval.vlm_qualification import VLMTaskFamily

        if (
            type(self.family) is not VLMTaskFamily
            or type(self.tier) is not VLMTaskTier
            or self.status not in ("qualified", "opted_out", "unqualified")
            or (self.status == "qualified") != (self.reason is None)
            or (self.status == "opted_out") != (self.opt_out_purpose is not None)
        ):
            raise VLMContractError("VLM admission record is invalid")

    @property
    def admitted(self) -> bool:
        """Return whether the provider was allowed to run."""
        return self.status != "unqualified"

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready admission record."""
        return {
            "schema_version": QUALIFICATION_ADMISSION_SCHEMA_VERSION,
            "family": self.family.value,
            "tier": self.tier.value,
            "status": self.status,
            "admitted": self.admitted,
            "reason": self.reason,
            "report_digest": self.report_digest,
            "profile_digest": self.profile_digest,
            "opt_out": None
            if self.opt_out_purpose is None
            else {
                "purpose": self.opt_out_purpose.value,
                "reference_digest": self.opt_out_reference_digest,
            },
        }


@dataclass(frozen=True, slots=True)
class AdmittedVLMResult:
    """A provider result together with the admission that allowed or withheld it.

    Args:
        result: The validated draft, or a ``provider_unqualified`` abstention
            produced without calling the provider.
        admission: How the request was admitted or withheld.
    """

    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[
        NoticeKind.VISUAL_DESCRIPTION
    ]

    result: VLMResult
    admission: VLMAdmission

    @property
    def notice(self) -> str:
        """Return the mandatory non-diagnostic notice of the wrapped result."""
        return self.result.notice

    @property
    def abstention(self) -> AbstentionRecord | None:
        """Return the wrapped result's abstention, if any."""
        return self.result.abstention

    def reviewed_text(self, *, reviewer_confirmed: bool) -> str:
        """Return the protected draft only after explicit human review.

        Raises:
            VLMContractError: Confirmation is absent or the result abstained.
        """
        return self.result.reviewed_text(reviewer_confirmed=reviewer_confirmed)

    def to_json(self) -> str:
        """Return the result metadata with the admission record under ``qualification``."""
        payload = json.loads(self.result.to_json())
        payload["qualification"] = self.admission.to_dict()
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )


def run_qualified_vlm(
    provider: EdgeVLMProvider,
    request: VLMRequest,
    *,
    task: VLMTask,
    report: VLMQualificationReport | None = None,
    opt_out: QualificationOptOut | None = None,
) -> AdmittedVLMResult:
    """Run a provider only when a matching report or permitted opt-out admits it.

    A report admits the request when it qualified, its model and preprocessing
    digests and backend match the provider's current metadata, and it covers
    ``task.family``. Without one, a ``wellness`` or ``research`` opt-out admits
    a Wellness-tier task and a ``research`` opt-out admits a Borderline-tier
    task. A Medical Device-tier task always needs a report. A withheld request
    returns a ``provider_unqualified`` abstention before inference.

    Args:
        provider: Trusted offline adapter with pinned metadata.
        request: Bounded, validated image/prompt request.
        task: Task family and tier being requested.
        report: Qualification report for this provider, if any.
        opt_out: Explicit opt-out, if the caller waives the report.

    Returns:
        The validated result, or an abstention, with its admission record.

    Raises:
        VLMContractError: The request, task, opt-out or provider metadata is
            invalid, or an admitted provider's result fails validation.
    """
    from openmed.eval.vlm_qualification import VLMQualificationReport

    if (
        type(request) is not VLMRequest
        or type(task) is not VLMTask
        or (opt_out is not None and type(opt_out) is not QualificationOptOut)
    ):
        raise VLMContractError("qualified VLM admission rejected")
    try:
        metadata = provider.metadata
        valid = type(metadata) is LocalProviderMetadata
        if valid:
            metadata.__post_init__()
    except Exception:
        valid = False
    if not valid:
        raise VLMContractError("qualified VLM admission rejected")

    report_digest = profile_digest = None
    if report is None:
        reason: str | None = "report_missing"
    elif type(report) is not VLMQualificationReport:
        reason = "report_invalid"
    else:
        report_digest, profile_digest = report.digest, report.profile_digest
        reason = report.check(metadata, family=task.family).reason
    fields: Mapping[str, Any] = {
        "family": task.family,
        "tier": task.tier,
        "report_digest": report_digest,
        "profile_digest": profile_digest,
    }
    if reason is None:
        admission = VLMAdmission(status="qualified", **fields)
    elif opt_out is not None and opt_out.purpose in _PERMITTED_OPT_OUTS[task.tier]:
        admission = VLMAdmission(
            status="opted_out",
            reason=reason,
            opt_out_purpose=opt_out.purpose,
            opt_out_reference_digest=opt_out.reference_digest,
            **fields,
        )
    else:
        withheld = "opt_out_not_permitted" if opt_out is not None else reason
        return AdmittedVLMResult(
            result=VLMResult(
                request_digest=request.digest,
                runtime=RuntimeMetadata(
                    provider=metadata, duration_ms=0, output_tokens=0
                ),
                abstention=AbstentionRecord(
                    stage=AbstentionStage.INFERENCE,
                    reason=AbstentionReason.PROVIDER_UNQUALIFIED,
                ),
            ),
            admission=VLMAdmission(status="unqualified", reason=withheld, **fields),
        )
    return AdmittedVLMResult(
        result=run_local_vlm(provider, request), admission=admission
    )
