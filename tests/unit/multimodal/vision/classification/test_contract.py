"""Synthetic, offline checks of the image classifier boundary."""

import json
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import pytest

from openmed.multimodal.vision.classification.contract import (
    ImageClassifierDeclaration,
    ImageClassifierError,
    ImageFinding,
    run_quality_gated_classifier,
)
from openmed.multimodal.vision.providers.base import NON_DIAGNOSTIC_NOTICE, ImageInput
from openmed.multimodal.vision.safety import QualityPolicy

VECTOR = json.loads(
    (Path(__file__).parents[4] / "fixtures/parity/image_findings_v1.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture
def policy():
    return QualityPolicy(
        min_short_side=8,
        min_long_side=8,
        min_luminance=0.1,
        max_luminance=0.9,
        min_contrast=0.0,
        min_sharpness=0.0,
        max_dark_fraction=0.5,
        max_bright_fraction=0.5,
    )


@pytest.fixture
def image():
    pil = pytest.importorskip("PIL.Image")
    output = BytesIO()
    pil.new("L", (16, 16), 128).save(output, "PNG")
    return ImageInput(
        data=output.getvalue(), media_type="image/png", width=16, height=16
    )


@pytest.fixture
def declaration():
    return ImageClassifierDeclaration(
        input_kind=VECTOR["input_kind"],
        labels=tuple(VECTOR["labels"]),
        thresholds=tuple(VECTOR["thresholds"]),
        model_digest="a" * 64,
        preprocessing_digest="b" * 64,
        requires_network=False,
    )


class FakeClassifier:
    def __init__(self, declaration):
        self.declaration = declaration
        self.scores = VECTOR["scores"].copy()
        self.calls = 0

    def classify(self, image):
        self.calls += 1
        return self.scores


@pytest.mark.integration
def test_findings_match_shared_vector_and_report_omits_scores(
    image, policy, declaration
):
    provider = FakeClassifier(declaration)
    quality, result = run_quality_gated_classifier(provider, image, policy)
    assert quality.accepted and provider.calls == 1
    assert result.review_required is True
    assert result.notice == NON_DIAGNOSTIC_NOTICE
    assert [asdict(item) for item in result.findings] == VECTOR["findings"]
    assert json.loads(result.to_json()) == {
        "schema_version": "openmed.vision.image_findings.v1",
        "image_digest": image.digest,
        "policy_digest": policy.digest,
        "declaration_digest": declaration.digest,
        "model_digest": declaration.model_digest,
        "preprocessing_digest": declaration.preprocessing_digest,
        "labels": VECTOR["labels"],
        "finding_count": len(VECTOR["labels"]),
        "above_threshold_count": VECTOR["above_threshold_count"],
        "review_required": True,
    }
    assert (
        replace(declaration, thresholds=(0.6, 0.8, 0.25)).digest != declaration.digest
    )


@pytest.mark.integration
def test_abstention_does_not_even_read_provider_metadata(image, policy):
    class Untouchable:
        def __getattribute__(self, name):
            pytest.fail("provider accessed during abstention")

    for source in (image, replace(image, data=b"corrupt")):
        quality, result = run_quality_gated_classifier(
            Untouchable(), source, replace(policy, min_long_side=32)
        )
        assert not quality.accepted and result is None


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"requires_network": True}, "image_classifier_network_required"),
        ({"requires_network": 0}, "image_classifier_network_required"),
        ({"labels": ("dot", "dot", "ring")}, "image_classifier_invalid_declaration"),
        (
            {"labels": ("private/path", "dot", "ring")},
            "image_classifier_invalid_declaration",
        ),
        ({"input_kind": ""}, "image_classifier_invalid_declaration"),
        ({"thresholds": (0.1,)}, "image_classifier_invalid_declaration"),
        ({"thresholds": (0, float("nan"), 1)}, "image_classifier_invalid_declaration"),
        ({"model_digest": "private/path"}, "image_classifier_invalid_declaration"),
    ],
)
def test_invalid_declaration(declaration, changes, code):
    with pytest.raises(ImageClassifierError) as exc:
        replace(declaration, **changes)
    assert exc.value.code == code
    assert "private" not in str(exc.value)


def test_network_declaration_is_rechecked_before_inference(image, policy, declaration):
    provider = FakeClassifier(declaration)
    object.__setattr__(declaration, "requires_network", True)
    with pytest.raises(ImageClassifierError) as exc:
        run_quality_gated_classifier(provider, image, policy)
    assert exc.value.code == "image_classifier_network_required"
    assert provider.calls == 0


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True, "raw"])
def test_invalid_scores_are_refused(score):
    with pytest.raises(ImageClassifierError) as exc:
        ImageFinding(label="dot", score=score, threshold=0.5)
    assert exc.value.code == "image_classifier_invalid_score"


@pytest.mark.parametrize(
    ("scores", "code"),
    [
        ({"private/path": 0.4}, "image_classifier_undeclared_label"),
        ({"stripe": 0.5}, "image_classifier_missing_label"),
        ({**VECTOR["scores"], "ring": float("-inf")}, "image_classifier_invalid_score"),
        (b"private pixels", "image_classifier_invalid_result"),
    ],
)
def test_rejects_unsafe_or_partial_provider_output(
    image, policy, declaration, scores, code
):
    provider = FakeClassifier(declaration)
    provider.scores = scores
    with pytest.raises(ImageClassifierError) as exc:
        run_quality_gated_classifier(provider, image, policy)
    assert exc.value.code == code
    assert "private" not in repr(exc.value.to_dict())


def test_provider_cannot_change_the_operating_points(image, policy, declaration):
    class Mutating(FakeClassifier):
        def classify(self, image):
            object.__setattr__(self.declaration, "thresholds", (1, 1, 1))
            return self.scores

    _, result = run_quality_gated_classifier(Mutating(declaration), image, policy)
    assert result.findings[0].threshold == 0.5
    with pytest.raises(ImageClassifierError, match="refused"):
        replace(result, image_digest="private/path")
    with pytest.raises(ImageClassifierError, match="refused"):
        replace(result, findings=result.findings[:1])


def test_private_provider_errors_are_suppressed(image, policy, declaration):
    class Broken(FakeClassifier):
        def classify(self, image):
            raise RuntimeError("private/path")

    with pytest.raises(ImageClassifierError) as exc:
        run_quality_gated_classifier(Broken(declaration), image, policy)
    assert exc.value.code == "image_classifier_provider_failed"
    assert exc.value.__context__ is None
    assert "private" not in str(exc.value)
