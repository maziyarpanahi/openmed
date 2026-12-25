"""Offline multi-label classification of quality-checked whole images.

Adapters are trusted local code. Their declarations describe the pack's
operating points and assets, and do not enforce process isolation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from typing import ClassVar, Protocol

from openmed.core.errors import OpenMedError
from openmed.multimodal.notices import NOTICE_CATALOG, MultimodalNotice, NoticeKind
from openmed.multimodal.vision.providers.base import NON_DIAGNOSTIC_NOTICE, ImageInput
from openmed.multimodal.vision.safety.quality_gate import (
    QualityPolicy,
    QualityReport,
    assess_image_quality,
)

_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_LABELS = 1024


class ImageClassifierError(OpenMedError):
    """Classification refused with a stable code and no provider output."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ImageClassifierError("Image classification refused.", code=code)


def _is_code(value: object) -> bool:
    return type(value) is str and _CODE.fullmatch(value) is not None


def _probability(value: float) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def _check_digest(value: str) -> None:
    _require(
        type(value) is str and _DIGEST.fullmatch(value) is not None,
        "image_classifier_invalid_declaration",
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageClassifierDeclaration:
    """Pinned pack metadata for a single local classifier.

    Args:
        input_kind: Pack-defined code for the expected whole-image input.
        labels: Unique public label codes in stable output order.
        thresholds: One inclusive operating point per label, in the same order.
        model_digest: SHA-256 of the local model assets.
        preprocessing_digest: SHA-256 of the preprocessing configuration.
        requires_network: Must be explicitly false for local inference.
    """

    input_kind: str
    labels: tuple[str, ...]
    thresholds: tuple[float, ...]
    model_digest: str
    preprocessing_digest: str
    requires_network: bool

    def __post_init__(self) -> None:
        _require(self.requires_network is False, "image_classifier_network_required")
        _require(_is_code(self.input_kind), "image_classifier_invalid_declaration")
        _require(
            type(self.labels) is tuple
            and 0 < len(self.labels) <= _MAX_LABELS
            and all(_is_code(label) for label in self.labels)
            and len(set(self.labels)) == len(self.labels),
            "image_classifier_invalid_declaration",
        )
        _require(
            type(self.thresholds) is tuple
            and len(self.thresholds) == len(self.labels)
            and all(_probability(t) for t in self.thresholds),
            "image_classifier_invalid_declaration",
        )
        _check_digest(self.model_digest)
        _check_digest(self.preprocessing_digest)

    @property
    def digest(self) -> str:
        """Bind results to the exact label order, operating points and assets."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageFinding:
    """One in-memory score evaluated against its pack's inclusive threshold.

    Args:
        label: Declared public label code.
        score: Finite normalized classifier score.
        threshold: Operating point supplied by the declaration.
    """

    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[
        NoticeKind.VISUAL_DESCRIPTION
    ]
    label: str
    score: float
    threshold: float
    above_threshold: bool = field(init=False)

    def __post_init__(self) -> None:
        _require(_is_code(self.label), "image_classifier_invalid_result")
        _require(_probability(self.score), "image_classifier_invalid_score")
        _require(_probability(self.threshold), "image_classifier_invalid_declaration")
        object.__setattr__(self, "above_threshold", self.score >= self.threshold)


class ImageClassifier(Protocol):
    """Adapter for a trusted, pre-provisioned local image classifier."""

    @property
    def declaration(self) -> ImageClassifierDeclaration:
        """Return the pack's local capability declaration without I/O."""
        ...

    def classify(self, image: ImageInput) -> dict[str, float]:
        """Return one score for each declared label, without retaining the input."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageClassificationResult:
    """Review-only findings with provenance and no retained image or provider.

    Args:
        image_digest: SHA-256 of the assessed input bytes.
        policy_digest: SHA-256 of the applied quality policy.
        declaration: Pack assets, label codes and operating points.
        findings: Complete findings in declaration order.
    """

    image_digest: str
    policy_digest: str
    declaration: ImageClassifierDeclaration
    findings: tuple[ImageFinding, ...] = field(repr=False)
    notice: ClassVar[str] = NON_DIAGNOSTIC_NOTICE
    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[
        NoticeKind.VISUAL_DESCRIPTION
    ]
    review_required: ClassVar[bool] = True

    def __post_init__(self) -> None:
        _check_digest(self.image_digest)
        _check_digest(self.policy_digest)
        _require(
            type(self.declaration) is ImageClassifierDeclaration,
            "image_classifier_invalid_declaration",
        )
        _require(
            type(self.findings) is tuple
            and len(self.findings) == len(self.declaration.labels)
            and all(
                type(item) is ImageFinding
                and item.label == self.declaration.labels[i]
                and item.threshold == self.declaration.thresholds[i]
                for i, item in enumerate(self.findings)
            ),
            "image_classifier_invalid_result",
        )

    def to_json(self) -> str:
        """Report only controlled labels, counts, review status and digests."""
        return json.dumps(
            {
                "schema_version": "openmed.vision.image_findings.v1",
                "image_digest": self.image_digest,
                "policy_digest": self.policy_digest,
                "declaration_digest": self.declaration.digest,
                "model_digest": self.declaration.model_digest,
                "preprocessing_digest": self.declaration.preprocessing_digest,
                "labels": self.declaration.labels,
                "finding_count": len(self.findings),
                "above_threshold_count": sum(f.above_threshold for f in self.findings),
                "review_required": self.review_required,
            },
            sort_keys=True,
            separators=(",", ":"),
        )


def run_quality_gated_classifier(
    provider: ImageClassifier, image: ImageInput, policy: QualityPolicy
) -> tuple[QualityReport, ImageClassificationResult | None]:
    """Check image quality before accessing even the provider's declaration.

    Args:
        provider: Trusted local classifier with a fixed declaration.
        image: Protected encoded image for whole-image classification.
        policy: Explicit quality thresholds chosen for this task.

    Returns:
        The quality report and review-only findings, or None on abstention.

    Raises:
        ImageClassifierError: The declaration, adapter or score map was rejected.
    """
    quality = assess_image_quality(image, policy)
    if not quality.accepted:
        return quality, None

    try:
        declaration = provider.declaration
    except Exception:
        declaration = None
    if type(declaration) is not ImageClassifierDeclaration:
        raise ImageClassifierError(
            "Invalid classifier declaration.",
            code="image_classifier_invalid_declaration",
        )
    # Revalidate and snapshot immutable fields before control returns to the adapter.
    declaration = replace(declaration)
    try:
        scores = provider.classify(image)
    except Exception:
        scores = None
    # Raise outside the handler to avoid chaining a private provider exception.
    if scores is None:
        raise ImageClassifierError(
            "Local classifier failed.", code="image_classifier_provider_failed"
        )
    _require(type(scores) is dict, "image_classifier_invalid_result")
    labels = set(declaration.labels)
    _require(
        all(type(key) is str and key in labels for key in scores),
        "image_classifier_undeclared_label",
    )
    _require(len(scores) == len(labels), "image_classifier_missing_label")
    findings = tuple(
        ImageFinding(label=label, score=scores[label], threshold=threshold)
        for label, threshold in zip(
            declaration.labels, declaration.thresholds, strict=True
        )
    )
    return quality, ImageClassificationResult(
        image_digest=quality.image_digest,
        policy_digest=policy.digest,
        declaration=declaration,
        findings=findings,
    )
