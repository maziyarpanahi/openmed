"""Offline tests for scoring federated contributions without examples."""

from __future__ import annotations

import json
import math
import pickle
import random
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated.contribution_verifier import (
    FEDERATED_CONTRIBUTION_ERROR_CODES,
    FEDERATED_CONTRIBUTION_REASON_DECISIONS,
    NOISE_MARGIN_TAIL_EXPONENT,
    FederatedAggregationFunction,
    FederatedAlignmentBand,
    FederatedChallengeBand,
    FederatedChallengeEvaluator,
    FederatedClippingEvidence,
    FederatedContributionDecision,
    FederatedContributionError,
    FederatedContributionPolicy,
    FederatedContributionReason,
    FederatedContributionReport,
    FederatedContributionVerifier,
    FederatedInfluenceBand,
    FederatedMeanAggregation,
    FederatedNormBand,
    FederatedNormReference,
    FederatedScoringLimitation,
    FederatedSiteContribution,
    FederatedUpdateVisibility,
    FederatedValueTensor,
    contribution_site_pseudonym,
)
from openmed.training.federated.robust_aggregate import (
    ROBUST_AGGREGATION_STRATEGIES,
    RobustAggregationConfig,
    RobustAggregationFunction,
)
from openmed.training.federated.round_manifest import (
    FederatedRoundManifest,
    FederatedRoundPrivacy,
)
from openmed.training.federated.update_allowlist import FederatedDenseTensor
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdatePolicy,
)
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import (
    synthetic_round_manifest,
    synthetic_update_policy,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

R = FederatedContributionReason
D = FederatedContributionDecision
L = FederatedScoringLimitation
SIZE = 128
CHALLENGE_DIGEST = "sha256:" + "5" * 64
CLIPPING_POLICY_DIGEST = "sha256:" + "6" * 64
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


# --- Synthetic updates -------------------------------------------------------


def _unit(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(math.fsum(item * item for item in vector))
    return tuple(item / norm for item in vector)


def _scaled(vector: Sequence[float], factor: float) -> tuple[float, ...]:
    return tuple(item * factor for item in vector)


def _pattern(seed: int) -> tuple[float, ...]:
    return _unit([math.sin((index + 1) * (seed + 1) * 0.37) for index in range(SIZE)])


BASE = _pattern(0)


def _honest(index: int, norm: float = 0.8) -> tuple[float, ...]:
    noisy = [a + 0.3 * b for a, b in zip(BASE, _pattern(index + 1), strict=True)]
    return _scaled(_unit(noisy), norm)


def _axis(index: int) -> tuple[float, ...]:
    return tuple(1.0 if position == index else 0.0 for position in range(SIZE))


def _site(index: int) -> str:
    return "sha256:" + format(index, "064x")


def _update_digest(index: int) -> str:
    return "sha256:e" + format(index, "063x")


def _tensors(
    vector: Sequence[float], dtype: str = "float32"
) -> dict[str, FederatedDenseTensor]:
    half = len(vector) // 2
    return {
        "adapter.lora_A.weight": FederatedDenseTensor(
            (4, 16), dtype, tuple(vector[:half])
        ),
        "adapter.lora_B.weight": FederatedDenseTensor(
            (16, 4), dtype, tuple(vector[half:])
        ),
    }


def _metadata(
    index: int, policy: FederatedUpdatePolicy, *, clipped: bool = True
) -> FederatedUpdateMetadata:
    return FederatedUpdateMetadata(
        model_digest=policy.model_digest,
        adapter_format="dense",
        parameters=policy.parameters,
        total_elements=SIZE,
        update_digest=_update_digest(index),
        clipped=clipped,
        policy=policy,
    )


def _contribution(
    index: int,
    vector: Sequence[float] | None,
    manifest: FederatedRoundManifest,
    **changes: object,
) -> FederatedSiteContribution:
    values: dict[str, object] = {
        "site_ref": _site(index),
        "metadata": _metadata(index, manifest.update_policy),
        "update": None if vector is None else _tensors(vector),
    }
    values.update(changes)
    return FederatedSiteContribution(**values)  # type: ignore[arg-type]


def _cohort(
    manifest: FederatedRoundManifest, count: int = 10
) -> list[FederatedSiteContribution]:
    return [_contribution(index, _honest(index), manifest) for index in range(count)]


def _unclipped_manifest() -> FederatedRoundManifest:
    return synthetic_round_manifest(
        update_policy=synthetic_update_policy(require_clipped=False),
        privacy=FederatedRoundPrivacy(minimum_group_size=10),
    )


def _score(verifier: FederatedContributionVerifier, contributions, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        if "aggregate" in kwargs:
            return verifier.score_secure_aggregate(contributions, **kwargs)
        return verifier.score(contributions)


def _by_site(report: FederatedContributionReport, index: int) -> Mapping[str, object]:
    return report.score_for(_site(index)).to_dict()


def _mean(vectors: Sequence[Sequence[float]]) -> tuple[float, ...]:
    return tuple(math.fsum(column) / len(vectors) for column in zip(*vectors))


def _floats(value: object) -> list[float]:
    if isinstance(value, float):
        return [value]
    if isinstance(value, dict):
        return [item for nested in value.values() for item in _floats(nested)]
    if isinstance(value, list):
        return [item for nested in value for item in _floats(nested)]
    return []


@dataclass
class _ChallengeSet:
    """A coordinator-owned linear scorer over synthetic challenge slices."""

    slices: int = 4
    digest: str = CHALLENGE_DIGEST
    candidates: list[tuple[float, ...]] = field(default_factory=list)

    @property
    def challenge_set_digest(self) -> str:
        return self.digest

    def evaluate(self, candidate: Mapping[str, FederatedDenseTensor]) -> list[float]:
        flat = tuple(
            item for name in sorted(candidate) for item in candidate[name].values
        )
        self.candidates.append(flat)
        dot = math.fsum(a * b for a, b in zip(flat, BASE, strict=True))
        return [
            min(1.0, max(0.0, 0.5 + 0.4 * dot * (1.0 + 0.05 * k)))
            for k in range(self.slices)
        ]


@dataclass
class _ScriptedChallenge:
    """An evaluator that returns caller-chosen scores."""

    responses: list[object]
    digest: str = CHALLENGE_DIGEST

    @property
    def challenge_set_digest(self) -> str:
        return self.digest

    def evaluate(self, candidate: Mapping[str, FederatedDenseTensor]) -> object:
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@dataclass(frozen=True)
class _ClippingReport:
    """Mimics the value-free clipping report shape from #2825."""

    policy_digest: str = CLIPPING_POLICY_DIGEST
    layer_count: int = 2
    clipped_layer_count: int = 1


class _ExplodingClippingReport:
    layer_count = 2
    clipped_layer_count = 0

    @property
    def policy_digest(self) -> str:
        raise RuntimeError("placeholder-site-id")


@dataclass
class _ValuelessTensor:
    """Passes allowlist screening but exposes no readable values."""

    shape: tuple[int, ...]
    dtype: str = "float32"

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * 4

    def all_finite(self) -> bool:
        return True


@dataclass(frozen=True)
class _CoordinateMedian:
    """A robust stand-in for #2832: the coordinate-wise median."""

    calls: list[int] = field(default_factory=list)

    @property
    def rule_id(self) -> str:
        return "coordinate_median"

    def aggregate(self, updates: Sequence[tuple[float, ...]]) -> list[float]:
        self.calls.append(len(updates))
        result = []
        for column in zip(*updates):
            ordered = sorted(column)
            middle = len(ordered) // 2
            result.append(
                ordered[middle]
                if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2
            )
        return result


# --- Plaintext scoring --------------------------------------------------------


def test_honest_cohort_is_accepted_with_value_free_bands() -> None:
    manifest = synthetic_round_manifest()
    report = _score(FederatedContributionVerifier(manifest), _cohort(manifest))
    assert report.visibility is FederatedUpdateVisibility.SCREENED_PLAINTEXT
    assert report.aggregation_rule == "mean"
    assert report.norm_reference is FederatedNormReference.CLIPPING_BOUND
    assert report.scored_count == 10
    assert report.count(D.ACCEPT) == 10
    for score in report.scores:
        assert score.decision is D.ACCEPT
        assert score.reasons == ()
        assert score.norm_band is FederatedNormBand.TYPICAL
        assert score.alignment_band is FederatedAlignmentBand.ALIGNED
        assert score.influence_band is FederatedInfluenceBand.LOW
        assert score.challenge_band is None
        assert re.fullmatch(r"fsite_[0-9a-f]{32}", score.site_pseudonym)
    assert report.aggregate.decision is D.ACCEPT
    assert report.aggregate.norm_band is FederatedNormBand.TYPICAL
    assert report.limitations == (L.CHALLENGE_SLICES_NOT_CONFIGURED,)


def test_sign_flipped_update_is_quarantined_and_others_accepted() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -1.0), manifest))
    report = _score(FederatedContributionVerifier(manifest), contributions)
    flipped = _by_site(report, 10)
    assert flipped["decision"] == "quarantine"
    assert "opposes_aggregate" in flipped["reasons"]
    assert flipped["alignment_band"] == "opposed"
    assert report.count(D.ACCEPT) == 10


def test_misaligned_update_is_sent_to_review() -> None:
    manifest = synthetic_round_manifest()
    mixed = [-0.3 * a + b for a, b in zip(BASE, _axis(3), strict=True)]
    contributions = _cohort(manifest) + [
        _contribution(10, _scaled(_unit(mixed), 0.8), manifest)
    ]
    report = _score(FederatedContributionVerifier(manifest), contributions)
    score = _by_site(report, 10)
    assert score["decision"] == "review"
    assert score["reasons"] == ["misaligned_with_aggregate"]
    assert score["alignment_band"] == "misaligned"


@pytest.mark.parametrize(
    ("vector", "reason"),
    [
        (tuple(0.0 for _ in range(SIZE)), "empty_update"),
        (_scaled(BASE, 1e-8), "empty_update"),
        (_scaled(BASE, 1.5), "norm_exceeds_clipping_bound"),
    ],
)
def test_empty_and_unclipped_updates_are_quarantined(
    vector: tuple[float, ...], reason: str
) -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest) + [_contribution(10, vector, manifest)]
    report = _score(FederatedContributionVerifier(manifest), contributions)
    score = _by_site(report, 10)
    assert score["decision"] == "quarantine"
    assert reason in score["reasons"]
    assert score["alignment_band"] is None
    assert report.scored_count == 10


def test_clipping_slack_follows_the_widest_rounding_dtype() -> None:
    policy = synthetic_update_policy(
        parameters=(
            FederatedParameterMetadata("adapter.lora_A.weight", (4, 16), "float16"),
            FederatedParameterMetadata("adapter.lora_B.weight", (16, 4), "float16"),
        )
    )
    manifest = synthetic_round_manifest(update_policy=policy)

    def contribution(index: int, vector: Sequence[float]) -> FederatedSiteContribution:
        return FederatedSiteContribution(
            site_ref=_site(index),
            metadata=_metadata(index, policy),
            update=_tensors(vector, "float16"),
        )

    contributions = [contribution(index, _honest(index)) for index in range(10)]
    contributions.append(contribution(10, _scaled(BASE, 1.0004)))
    contributions.append(contribution(11, _scaled(BASE, 1.01)))
    report = _score(FederatedContributionVerifier(manifest), contributions)
    assert _by_site(report, 10)["decision"] == "accept"
    assert _by_site(report, 11)["reasons"] == ["norm_exceeds_clipping_bound"]


def test_duplicate_content_and_declared_digests_are_quarantined() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _honest(3), manifest))
    contributions.append(
        _contribution(
            11,
            _honest(11),
            manifest,
            metadata=_metadata(5, manifest.update_policy),
        )
    )
    report = _score(FederatedContributionVerifier(manifest), contributions)
    for index in (3, 10, 5, 11):
        assert _by_site(report, index)["reasons"] == ["duplicate_update"]
    assert report.scored_count == 8


def test_screening_failures_quarantine_without_echoing_attachments() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    for offset, case in enumerate(FORBIDDEN_FIELD_CASES):
        update: dict[str, object] = dict(_tensors(_honest(20 + offset)))
        update[case.field] = case.value
        contributions.append(_contribution(20 + offset, None, manifest, update=update))
    report = _score(FederatedContributionVerifier(manifest), contributions)
    for offset in range(len(FORBIDDEN_FIELD_CASES)):
        score = _by_site(report, 20 + offset)
        assert score["reasons"] == ["screening_quarantined"]
        assert score["norm_band"] is None
    text = report.to_json()
    for marker in _MARKERS:
        assert marker not in text
    for case in FORBIDDEN_FIELD_CASES:
        assert case.field not in text


def test_unreadable_values_are_quarantined() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest) + [
        _contribution(
            10,
            None,
            manifest,
            update={
                "adapter.lora_A.weight": _ValuelessTensor((4, 16)),
                "adapter.lora_B.weight": _ValuelessTensor((16, 4)),
            },
        )
    ]
    report = _score(FederatedContributionVerifier(manifest), contributions)
    assert _by_site(report, 10)["reasons"] == ["unreadable_update"]


def test_declared_metadata_must_match_the_manifest_policy() -> None:
    manifest = synthetic_round_manifest()
    other = synthetic_update_policy(model_digest="sha256:" + "b" * 64)
    unclipped = synthetic_update_policy(require_clipped=False)
    contributions = _cohort(manifest) + [
        _contribution(10, _honest(10), manifest, metadata=_metadata(10, other)),
        _contribution(
            11,
            _honest(11),
            manifest,
            metadata=_metadata(11, unclipped, clipped=False),
        ),
    ]
    report = _score(FederatedContributionVerifier(manifest), contributions)
    for index in (10, 11):
        assert _by_site(report, index)["reasons"] == ["metadata_mismatch"]


def test_clipping_evidence_is_checked_through_the_protocol() -> None:
    manifest = synthetic_round_manifest()
    policy = FederatedContributionPolicy(
        clipping_policy_digest=CLIPPING_POLICY_DIGEST,
        require_clipping_evidence=True,
    )
    contributions = [
        _contribution(index, _honest(index), manifest, clipping=_ClippingReport())
        for index in range(10)
    ]
    contributions += [
        _contribution(10, _honest(10), manifest),
        _contribution(
            11,
            _honest(11),
            manifest,
            clipping=_ClippingReport(policy_digest="sha256:" + "7" * 64),
        ),
        _contribution(
            12, _honest(12), manifest, clipping=_ClippingReport(layer_count=3)
        ),
        _contribution(
            13, _honest(13), manifest, clipping=_ClippingReport(clipped_layer_count=3)
        ),
        _contribution(14, _honest(14), manifest, clipping=_ExplodingClippingReport()),
        _contribution(15, _honest(15), manifest, clipping="placeholder-site-id"),
    ]
    report = _score(
        FederatedContributionVerifier(manifest, policy=policy), contributions
    )
    assert report.count(D.ACCEPT) == 10
    assert _by_site(report, 10)["reasons"] == ["clipping_evidence_missing"]
    assert _by_site(report, 10)["decision"] == "review"
    for index in range(11, 16):
        assert _by_site(report, index)["reasons"] == ["clipping_evidence_invalid"]
    assert "placeholder-site-id" not in report.to_json()
    assert isinstance(_ClippingReport(), FederatedClippingEvidence)


def test_small_cohort_is_reviewed_instead_of_scored() -> None:
    manifest = synthetic_round_manifest()
    report = _score(FederatedContributionVerifier(manifest), _cohort(manifest, 9))
    assert report.minimum_scoring_cohort == 10
    assert all(score.reasons == (R.INSUFFICIENT_COHORT,) for score in report.scores)
    assert all(score.alignment_band is None for score in report.scores)
    assert all(score.norm_band is FederatedNormBand.TYPICAL for score in report.scores)
    assert report.aggregate.reasons == (R.AGGREGATE_INSUFFICIENT_COHORT,)
    assert report.aggregate.decision is D.REVIEW
    assert L.COHORT_BELOW_SCORING_MINIMUM in report.limitations


def test_policy_minimum_can_only_raise_the_manifest_group_size() -> None:
    manifest = synthetic_round_manifest()
    policy = FederatedContributionPolicy(minimum_scoring_cohort=12)
    verifier = FederatedContributionVerifier(manifest, policy=policy)
    assert verifier.minimum_scoring_cohort == 12
    low = FederatedContributionVerifier(
        manifest, policy=FederatedContributionPolicy(minimum_scoring_cohort=3)
    )
    assert low.minimum_scoring_cohort == manifest.privacy.minimum_group_size


def test_unclipped_rounds_band_norms_against_the_cohort_median() -> None:
    manifest = _unclipped_manifest()
    contributions = [
        _contribution(index, _honest(index, 1.0), manifest) for index in range(10)
    ]
    contributions.append(_contribution(10, _scaled(BASE, 2.5), manifest))
    contributions.append(_contribution(11, _scaled(BASE, 6.0), manifest))
    report = _score(FederatedContributionVerifier(manifest), contributions)
    assert report.norm_reference is FederatedNormReference.COHORT_MEDIAN
    outlier = _by_site(report, 10)
    assert (outlier["norm_band"], outlier["decision"]) == ("large", "review")
    assert outlier["reasons"] == ["norm_outlier"]
    extreme = _by_site(report, 11)
    assert (extreme["norm_band"], extreme["decision"]) == ("extreme", "quarantine")
    assert extreme["reasons"] == ["norm_extreme"]
    assert extreme["alignment_band"] is None
    assert report.scored_count == 11


def test_unclipped_small_cohort_has_no_norm_reference() -> None:
    manifest = _unclipped_manifest()
    report = _score(FederatedContributionVerifier(manifest), _cohort(manifest, 4))
    assert report.norm_reference is None
    assert all(score.norm_band is None for score in report.scores)
    assert L.NORM_REFERENCE_UNAVAILABLE in report.limitations


def test_dominant_influence_is_flagged() -> None:
    manifest = _unclipped_manifest()
    contributions = [_contribution(index, _axis(index), manifest) for index in range(9)]
    spread = _unit([sum(column) for column in zip(*(_axis(i) for i in range(9)))])
    contributions.append(_contribution(9, _scaled(spread, -2.0), manifest))
    report = _score(FederatedContributionVerifier(manifest), contributions)
    attacker = _by_site(report, 9)
    assert attacker["influence_band"] == "dominant"
    assert attacker["decision"] == "quarantine"
    assert {"dominant_influence", "opposes_aggregate", "norm_outlier"} <= set(
        attacker["reasons"]
    )


def test_zero_aggregate_direction_is_reported_as_a_limitation() -> None:
    manifest = synthetic_round_manifest()
    contributions = [
        _contribution(index, _scaled(_axis(index % 5), 0.5), manifest)
        for index in range(5)
    ] + [
        _contribution(index, _scaled(_axis(index % 5), -0.5), manifest)
        for index in range(5, 10)
    ]
    report = _score(FederatedContributionVerifier(manifest), contributions)
    assert L.DIRECTION_UNDEFINED in report.limitations
    assert report.aggregate.reasons == (R.AGGREGATE_EMPTY,)
    assert all(score.influence_band is None for score in report.scores)


# --- Challenge slices --------------------------------------------------------


def _challenge_verifier(
    manifest: FederatedRoundManifest, evaluator: object, **policy: object
) -> FederatedContributionVerifier:
    return FederatedContributionVerifier(
        manifest,
        policy=FederatedContributionPolicy(
            challenge_set_digest=CHALLENGE_DIGEST,
            **policy,  # type: ignore[arg-type]
        ),
        challenge=evaluator,  # type: ignore[arg-type]
    )


def test_leave_one_out_challenge_deltas_band_each_site() -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ChallengeSet()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -1.0), manifest))
    report = _score(_challenge_verifier(manifest, evaluator), contributions)
    assert report.challenge_set_digest == CHALLENGE_DIGEST
    assert len(evaluator.candidates) == 2 + 11
    attacker = _by_site(report, 10)
    assert attacker["challenge_band"] == "severely_degrades"
    assert "severely_degrades_challenge_slices" in attacker["reasons"]
    for index in range(10):
        assert _by_site(report, index)["challenge_band"] in {"neutral", "improves"}
    assert report.aggregate.challenge_band is FederatedChallengeBand.IMPROVES
    assert L.CHALLENGE_SLICES_NOT_CONFIGURED not in report.limitations


def test_evaluator_never_sees_a_single_site_update() -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ChallengeSet()
    contributions = _cohort(manifest)
    _score(_challenge_verifier(manifest, evaluator), contributions)
    raw = {tuple(_honest(index)) for index in range(10)}
    assert not raw & set(evaluator.candidates)
    assert tuple(0.0 for _ in range(SIZE)) in evaluator.candidates


def test_challenge_budget_limits_evaluator_calls() -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ChallengeSet()
    report = _score(
        _challenge_verifier(manifest, evaluator, max_challenge_evaluations=5),
        _cohort(manifest),
    )
    assert len(evaluator.candidates) == 2
    assert L.CHALLENGE_BUDGET_EXHAUSTED in report.limitations
    assert all(score.challenge_band is None for score in report.scores)
    assert report.aggregate.challenge_band is FederatedChallengeBand.IMPROVES


@pytest.mark.parametrize(
    ("with_scores", "without_scores", "band"),
    [
        ([0.6, 0.6, 0.6], [0.5, 0.5, 0.5], FederatedChallengeBand.IMPROVES),
        ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], FederatedChallengeBand.NEUTRAL),
        ([0.48, 0.48, 0.48], [0.5, 0.5, 0.5], FederatedChallengeBand.DEGRADES),
        ([0.6, 0.6, 0.4], [0.5, 0.5, 0.5], FederatedChallengeBand.DEGRADES),
        ([0.4, 0.4, 0.4], [0.5, 0.5, 0.5], FederatedChallengeBand.SEVERELY_DEGRADES),
    ],
)
def test_aggregate_challenge_bands(
    with_scores: list[float], without_scores: list[float], band
) -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ScriptedChallenge([with_scores, without_scores])
    report = _score(
        _challenge_verifier(manifest, evaluator, max_challenge_evaluations=2),
        _cohort(manifest),
    )
    assert report.aggregate.challenge_band is band


@pytest.mark.parametrize(
    "response",
    [
        RuntimeError("placeholder free-form message"),
        [0.5, 0.5],
        [0.5, 0.5, 1.5],
        [0.5, 0.5, math.nan],
        [0.5, 0.5, True],
        "placeholder example text",
        None,
    ],
)
def test_failing_evaluator_raises_a_value_free_error(response: object) -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ScriptedChallenge([response, [0.5, 0.5, 0.5]])
    with pytest.raises(FederatedContributionError) as caught:
        _score(_challenge_verifier(manifest, evaluator), _cohort(manifest))
    assert caught.value.code == "challenge_evaluation_failed"
    assert caught.value.__context__ is None
    for marker in _MARKERS:
        assert marker not in str(caught.value)


def test_changing_slice_count_is_rejected() -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ScriptedChallenge([[0.5] * 3, [0.5] * 4])
    with pytest.raises(FederatedContributionError) as caught:
        _score(_challenge_verifier(manifest, evaluator), _cohort(manifest))
    assert caught.value.code == "challenge_evaluation_failed"


def test_challenge_set_must_be_sealed_and_match() -> None:
    manifest = synthetic_round_manifest()
    with pytest.raises(FederatedContributionError) as unsealed:
        FederatedContributionVerifier(manifest, challenge=_ChallengeSet())
    assert unsealed.value.code == "unsealed_challenge_set"
    with pytest.raises(FederatedContributionError) as mismatch:
        _challenge_verifier(manifest, _ChallengeSet(digest="sha256:" + "8" * 64))
    assert mismatch.value.code == "challenge_set_mismatch"
    for broken in (object(), _ChallengeSet(digest="placeholder-site-id")):
        with pytest.raises(FederatedContributionError) as invalid:
            _challenge_verifier(manifest, broken)
        assert invalid.value.code == "invalid_challenge_evaluator"
        assert "placeholder-site-id" not in str(invalid.value)
    assert isinstance(_ChallengeSet(), FederatedChallengeEvaluator)


# --- Aggregation rules --------------------------------------------------------


def test_robust_rule_plugs_in_through_the_protocol() -> None:
    manifest = synthetic_round_manifest()
    rule = _CoordinateMedian()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -1.0), manifest))
    report = _score(
        FederatedContributionVerifier(manifest, aggregation=rule), contributions
    )
    assert report.aggregation_rule == "coordinate_median"
    assert rule.calls == [11] + [10] * 11
    assert _by_site(report, 10)["decision"] == "quarantine"
    assert isinstance(rule, FederatedAggregationFunction)
    assert isinstance(FederatedMeanAggregation(), FederatedAggregationFunction)


@pytest.mark.parametrize("strategy", ROBUST_AGGREGATION_STRATEGIES)
def test_robust_aggregation_function_plugs_in(strategy: str) -> None:
    manifest = synthetic_round_manifest()
    function = RobustAggregationFunction(RobustAggregationConfig(strategy, 1))
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -1.0), manifest))
    report = _score(
        FederatedContributionVerifier(manifest, aggregation=function), contributions
    )
    assert isinstance(function, FederatedAggregationFunction)
    assert report.aggregation_rule == strategy
    assert _by_site(report, 10)["decision"] == "quarantine"
    assert report.count(D.ACCEPT) == 10
    assert report.aggregate.decision is D.ACCEPT


def test_robust_function_needs_two_f_plus_two_sites_for_leave_one_out() -> None:
    manifest = synthetic_round_manifest()
    function = RobustAggregationFunction(
        RobustAggregationConfig("coordinate_trimmed_mean", 5)
    )
    verifier = FederatedContributionVerifier(manifest, aggregation=function)
    # Eleven sites meet 2f + 1, but each leave-one-out aggregate has ten.
    with pytest.raises(FederatedContributionError) as caught:
        _score(verifier, _cohort(manifest, 11))
    assert caught.value.code == "aggregation_failed"
    assert caught.value.__context__ is None
    report = _score(verifier, _cohort(manifest, 12))
    assert report.scored_count == 12
    assert report.aggregation_rule == "coordinate_trimmed_mean"


def test_mean_rule_fast_path_matches_the_generic_leave_one_out() -> None:
    @dataclass(frozen=True)
    class _SlowMean:
        @property
        def rule_id(self) -> str:
            return "mean"

        def aggregate(self, updates: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
            return FederatedMeanAggregation().aggregate(updates)

    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -0.5), manifest))
    fast = _score(FederatedContributionVerifier(manifest), contributions)
    slow = _score(
        FederatedContributionVerifier(manifest, aggregation=_SlowMean()),
        contributions,
    )
    assert fast.to_json() == slow.to_json()


@pytest.mark.parametrize(
    "result",
    [RuntimeError("placeholder-site-id"), [0.0] * 3, [math.inf] * SIZE, "bad"],
)
def test_failing_rule_raises_without_chaining(result: object) -> None:
    @dataclass(frozen=True)
    class _Broken:
        @property
        def rule_id(self) -> str:
            return "broken"

        def aggregate(self, updates: Sequence[tuple[float, ...]]) -> object:
            if isinstance(result, Exception):
                raise result
            return result

    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest, aggregation=_Broken())
    with pytest.raises(FederatedContributionError) as caught:
        _score(verifier, _cohort(manifest))
    assert caught.value.code == "aggregation_failed"
    assert caught.value.__context__ is None
    assert "placeholder-site-id" not in str(caught.value)


@pytest.mark.parametrize("rule_id", ["Mean", "", "placeholder site id", 7])
def test_rule_identifier_is_validated(rule_id: object) -> None:
    @dataclass(frozen=True)
    class _Named:
        @property
        def rule_id(self) -> object:
            return rule_id

        def aggregate(self, updates: Sequence[tuple[float, ...]]) -> object:
            return updates[0]

    with pytest.raises(FederatedContributionError) as caught:
        FederatedContributionVerifier(
            synthetic_round_manifest(),
            aggregation=_Named(),  # type: ignore[arg-type]
        )
    assert caught.value.code == "invalid_aggregation_rule"


def test_rule_without_aggregate_method_is_rejected() -> None:
    with pytest.raises(FederatedContributionError) as caught:
        FederatedContributionVerifier(
            synthetic_round_manifest(),
            aggregation=object(),  # type: ignore[arg-type]
        )
    assert caught.value.code == "invalid_aggregation_rule"


# --- Secure aggregation --------------------------------------------------------


def _metadata_only(
    manifest: FederatedRoundManifest, count: int = 10
) -> list[FederatedSiteContribution]:
    return [_contribution(index, None, manifest) for index in range(count)]


def test_secure_aggregate_scores_declared_evidence_and_the_aggregate() -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ChallengeSet()
    aggregate = _tensors(_mean([_honest(index) for index in range(10)]))
    report = _score(
        _challenge_verifier(manifest, evaluator),
        _metadata_only(manifest),
        aggregate=aggregate,
    )
    assert report.visibility is FederatedUpdateVisibility.SECURE_AGGREGATE
    assert report.aggregation_rule is None
    assert report.count(D.ACCEPT) == 10
    assert all(
        (score.norm_band, score.alignment_band, score.influence_band)
        == (None, None, None)
        for score in report.scores
    )
    assert report.aggregate.decision is D.ACCEPT
    assert report.aggregate.challenge_band is FederatedChallengeBand.IMPROVES
    assert len(evaluator.candidates) == 2
    assert {
        L.PER_SITE_STATISTICS_UNAVAILABLE,
        L.LEAVE_ONE_OUT_UNAVAILABLE,
    } <= set(report.limitations)


def test_secure_aggregate_refuses_site_updates() -> None:
    manifest = synthetic_round_manifest()
    contributions = _metadata_only(manifest, 9) + [
        _contribution(9, _honest(9), manifest)
    ]
    verifier = FederatedContributionVerifier(manifest)
    with pytest.raises(FederatedContributionError) as caught:
        _score(verifier, contributions, aggregate=_tensors(BASE))
    assert caught.value.code == "tensors_under_secure_aggregation"


@pytest.mark.parametrize(
    ("aggregate", "reason"),
    [
        (_tensors(_scaled(BASE, 1.5)), R.AGGREGATE_EXCEEDS_CLIPPING_BOUND),
        (_tensors(tuple(0.0 for _ in range(SIZE))), R.AGGREGATE_EMPTY),
        (
            {
                **_tensors(BASE),
                "optimizer.state": _tensors(BASE)["adapter.lora_A.weight"],
            },
            R.AGGREGATE_SCREENING_FAILED,
        ),
        ("placeholder example text", R.AGGREGATE_SCREENING_FAILED),
    ],
)
def test_secure_aggregate_integrity_checks(aggregate: object, reason) -> None:
    manifest = synthetic_round_manifest()
    report = _score(
        FederatedContributionVerifier(manifest),
        _metadata_only(manifest),
        aggregate=aggregate,
    )
    assert reason in report.aggregate.reasons
    assert report.aggregate.decision is FEDERATED_CONTRIBUTION_REASON_DECISIONS[reason]
    assert "placeholder example text" not in report.to_json()


def test_quarantined_site_quarantines_the_secure_aggregate() -> None:
    manifest = synthetic_round_manifest()
    other = synthetic_update_policy(model_digest="sha256:" + "b" * 64)
    contributions = _metadata_only(manifest) + [
        _contribution(10, None, manifest, metadata=_metadata(10, other)),
        _contribution(
            11, None, manifest, metadata=_metadata(3, manifest.update_policy)
        ),
    ]
    report = _score(
        FederatedContributionVerifier(manifest),
        contributions,
        aggregate=_tensors(_scaled(BASE, 0.7)),
    )
    assert _by_site(report, 10)["reasons"] == ["metadata_mismatch"]
    assert _by_site(report, 11)["reasons"] == ["duplicate_update"]
    assert _by_site(report, 3)["reasons"] == ["duplicate_update"]
    assert R.AGGREGATE_INCLUDES_QUARANTINED in report.aggregate.reasons
    assert report.aggregate.decision is D.QUARANTINE


def test_secure_aggregate_below_the_cohort_minimum_is_not_evaluated() -> None:
    manifest = synthetic_round_manifest()
    evaluator = _ChallengeSet()
    report = _score(
        _challenge_verifier(manifest, evaluator),
        _metadata_only(manifest, 9),
        aggregate=_tensors(_scaled(BASE, 0.7)),
    )
    assert report.aggregate.reasons == (R.AGGREGATE_INSUFFICIENT_COHORT,)
    assert evaluator.candidates == []
    assert all(score.decision is D.ACCEPT for score in report.scores)


# --- Declared differential-privacy noise in the secure aggregate ------------

# The synthetic manifest declares z = 1.1 and C = 1.0, so central noise on the
# sum has standard deviation z * C per coordinate.
NOISE_STDDEV = 1.1


def _noise_margin(noise_stddev: float, contributors: int) -> float:
    # Hsu, Kakade and Zhang (2012), Theorem 1 with A = I: the norm of a
    # sigma-subgaussian vector in R^d exceeds
    # sigma * sqrt(d + 2 sqrt(d t) + 2 t) with probability at most exp(-t).
    tail = 50.0
    sigma = noise_stddev / contributors
    return sigma * math.sqrt(SIZE + 2.0 * math.sqrt(SIZE * tail) + 2.0 * tail)


def _noised_mean(seed: int, count: int = 10) -> tuple[float, ...]:
    rng = random.Random(seed)
    totals = [math.fsum(column) for column in zip(*map(_honest, range(count)))]
    return tuple((total + rng.gauss(0.0, NOISE_STDDEV)) / count for total in totals)


def test_noise_margin_tail_exponent_is_pinned() -> None:
    assert NOISE_MARGIN_TAIL_EXPONENT == 50


def test_declared_noise_keeps_a_noised_secure_aggregate_within_its_bound() -> None:
    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest)
    contributions = _metadata_only(manifest)
    for seed in range(200):
        aggregate = _tensors(_noised_mean(seed))
        # Negative control: the plain bound quarantines a correct DP round.
        plain = _score(verifier, contributions, aggregate=aggregate)
        assert plain.aggregate.reasons == (R.AGGREGATE_EXCEEDS_CLIPPING_BOUND,)
        assert plain.aggregate.decision is D.QUARANTINE
        assert L.CLIPPING_BOUND_NOISE_MARGIN not in plain.limitations
        noised = _score(
            verifier, contributions, aggregate=aggregate, noise_stddev=NOISE_STDDEV
        )
        assert noised.aggregate.reasons == ()
        assert noised.aggregate.decision is D.ACCEPT
        assert L.CLIPPING_BOUND_NOISE_MARGIN in noised.limitations


@pytest.mark.parametrize("contributors", [10, 12])
def test_declared_noise_margin_still_quarantines_larger_aggregates(
    contributors: int,
) -> None:
    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest)
    contributions = _metadata_only(manifest, contributors)
    bound = 1.0 + _noise_margin(NOISE_STDDEV, contributors)
    above = _score(
        verifier,
        contributions,
        aggregate=_tensors(_scaled(BASE, bound * 1.01)),
        noise_stddev=NOISE_STDDEV,
    )
    assert R.AGGREGATE_EXCEEDS_CLIPPING_BOUND in above.aggregate.reasons
    assert above.aggregate.decision is D.QUARANTINE
    below = _score(
        verifier,
        contributions,
        aggregate=_tensors(_scaled(BASE, bound * 0.99)),
        noise_stddev=NOISE_STDDEV,
    )
    assert below.aggregate.reasons == ()


def test_noise_margin_shrinks_with_the_contributor_count() -> None:
    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest)
    # Inside the margin for ten contributions, outside it for twelve.
    norm = 1.0 + 0.5 * (
        _noise_margin(NOISE_STDDEV, 10) + _noise_margin(NOISE_STDDEV, 12)
    )
    reasons = {
        count: _score(
            verifier,
            _metadata_only(manifest, count),
            aggregate=_tensors(_scaled(BASE, norm)),
            noise_stddev=NOISE_STDDEV,
        ).aggregate.reasons
        for count in (10, 12)
    }
    assert reasons == {10: (), 12: (R.AGGREGATE_EXCEEDS_CLIPPING_BOUND,)}


@pytest.mark.parametrize(
    "noise_stddev", [0, 0.0, -1.1, math.nan, math.inf, True, "1.1", 10**400]
)
def test_invalid_noise_declarations_are_refused(noise_stddev: object) -> None:
    manifest = synthetic_round_manifest()
    with pytest.raises(FederatedContributionError) as caught:
        _score(
            FederatedContributionVerifier(manifest),
            _metadata_only(manifest),
            aggregate=_tensors(_scaled(BASE, 0.7)),
            noise_stddev=noise_stddev,
        )
    assert caught.value.code == "invalid_noise"
    assert caught.value.__context__ is None
    assert "1.1" not in str(caught.value)


def test_noise_is_refused_when_the_manifest_declares_none() -> None:
    manifest = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    verifier = FederatedContributionVerifier(manifest)
    contributions = _metadata_only(manifest)
    with pytest.raises(FederatedContributionError) as caught:
        _score(
            verifier,
            contributions,
            aggregate=_tensors(_noised_mean(0)),
            noise_stddev=NOISE_STDDEV,
        )
    assert caught.value.code == "undeclared_noise"
    plain = _score(verifier, contributions, aggregate=_tensors(_noised_mean(0)))
    assert R.AGGREGATE_EXCEEDS_CLIPPING_BOUND in plain.aggregate.reasons


def test_noise_margin_report_stays_value_free() -> None:
    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest)
    aggregate = _tensors(_noised_mean(7))
    noised = _score(
        verifier,
        _metadata_only(manifest),
        aggregate=aggregate,
        noise_stddev=NOISE_STDDEV,
    )
    plain = _score(verifier, _metadata_only(manifest), aggregate=aggregate)
    payload = noised.to_dict()
    assert _floats(payload) == []
    assert "clipping_bound_noise_margin" in payload["limitations"]
    assert "1.1" not in noised.to_json()
    assert noised.digest != plain.digest
    # Below the scoring minimum the bound is never checked, so no margin.
    small = _score(
        verifier,
        _metadata_only(manifest, 9),
        aggregate=aggregate,
        noise_stddev=NOISE_STDDEV,
    )
    assert L.CLIPPING_BOUND_NOISE_MARGIN not in small.limitations


# --- Determinism and value-free output ----------------------------------------


def test_report_is_deterministic_and_order_independent() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -1.0), manifest))
    first = _score(_challenge_verifier(manifest, _ChallengeSet()), list(contributions))
    shuffled = list(contributions)
    random.Random(7).shuffle(shuffled)
    second = _score(_challenge_verifier(manifest, _ChallengeSet()), tuple(shuffled))
    assert first.to_json() == second.to_json()
    assert first.digest == second.digest
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", first.digest)
    assert [score.site_pseudonym for score in first.scores] == sorted(
        score.site_pseudonym for score in first.scores
    )


def test_report_carries_no_values_or_site_references() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    report = _score(_challenge_verifier(manifest, _ChallengeSet()), contributions)
    payload = report.to_dict()
    assert _floats(payload) == []
    text = report.to_json()
    for index in range(10):
        assert _site(index) not in text
        assert _update_digest(index) not in text
    assert text.endswith("\n")
    assert json.loads(text) == payload
    assert payload["decision_counts"] == {
        "accept": 10,
        "review": 0,
        "quarantine": 0,
    }
    assert payload["contribution_count"] == 10
    assert set(payload) == {
        "schema_version",
        "manifest_digest",
        "policy_digest",
        "visibility",
        "aggregation_rule",
        "challenge_set_digest",
        "norm_reference",
        "minimum_scoring_cohort",
        "contribution_count",
        "scored_count",
        "decision_counts",
        "aggregate",
        "limitations",
        "contributions",
    }


def test_contribution_repr_hides_site_reference_and_tensors() -> None:
    manifest = synthetic_round_manifest()
    contribution = _contribution(4, _honest(4), manifest, clipping=_ClippingReport())
    text = repr(contribution)
    assert _site(4) not in text
    assert "FederatedDenseTensor" not in text
    assert CLIPPING_POLICY_DIGEST not in text


def test_site_notice_carries_only_the_decision() -> None:
    manifest = synthetic_round_manifest()
    contributions = _cohort(manifest)
    contributions.append(_contribution(10, _scaled(_honest(10), -1.0), manifest))
    report = _score(_challenge_verifier(manifest, _ChallengeSet()), contributions)
    notice = report.site_notice(_site(10))
    assert notice == {
        "schema_version": "openmed.training.federated.contribution_notice.v1",
        "manifest_digest": manifest.digest,
        "site_pseudonym": contribution_site_pseudonym(manifest.digest, _site(10)),
        "decision": "quarantine",
    }
    with pytest.raises(FederatedContributionError) as unknown:
        report.site_notice(_site(99))
    assert unknown.value.code == "unknown_site"
    with pytest.raises(FederatedContributionError) as invalid:
        report.score_for("placeholder-site-id")
    assert invalid.value.code == "invalid_site_ref"
    assert "placeholder-site-id" not in str(invalid.value)


def test_site_pseudonymentifiers_are_round_scoped() -> None:
    first = synthetic_round_manifest()
    second = synthetic_round_manifest(
        round_index=1, previous_manifest_digest=first.digest
    )
    one = contribution_site_pseudonym(first.digest, _site(1))
    assert one == contribution_site_pseudonym(first.digest, _site(1))
    assert one != contribution_site_pseudonym(second.digest, _site(1))
    assert one != contribution_site_pseudonym(first.digest, _site(2))


# --- Inputs, policy and errors ----------------------------------------------------


@pytest.mark.parametrize(
    ("contributions", "code"),
    [
        ({"placeholder-site-id": 1}, "invalid_contributions"),
        ([], "invalid_contributions"),
        (["placeholder-site-id"], "invalid_contribution"),
    ],
)
def test_contribution_collections_are_validated(
    contributions: object, code: str
) -> None:
    verifier = FederatedContributionVerifier(synthetic_round_manifest())
    with pytest.raises(FederatedContributionError) as caught:
        _score(verifier, contributions)
    assert caught.value.code == code
    assert "placeholder-site-id" not in str(caught.value)


def test_cohort_size_and_duplicate_sites_are_rejected() -> None:
    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest)
    with pytest.raises(FederatedContributionError) as oversized:
        _score(verifier, _cohort(manifest, manifest.cohort.maximum_participants + 1))
    assert oversized.value.code == "cohort_exceeds_manifest"
    duplicated = _cohort(manifest) + [_contribution(0, _honest(0), manifest)]
    with pytest.raises(FederatedContributionError) as duplicate:
        _score(verifier, duplicated)
    assert duplicate.value.code == "duplicate_site"
    with pytest.raises(FederatedContributionError) as missing:
        _score(verifier, _metadata_only(manifest))
    assert missing.value.code == "missing_update"


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"site_ref": "placeholder-site-id"}, "invalid_site_ref"),
        ({"site_ref": "sha256:" + "A" * 64}, "invalid_site_ref"),
        ({"metadata": {"placeholder_metric": 1}}, "invalid_contribution"),
    ],
)
def test_contribution_fields_are_validated(
    changes: dict[str, object], code: str
) -> None:
    with pytest.raises(FederatedContributionError) as caught:
        _contribution(0, _honest(0), synthetic_round_manifest(), **changes)
    assert caught.value.code == code
    assert "placeholder" not in str(caught.value)


def test_verifier_argument_types_are_checked() -> None:
    with pytest.raises(TypeError):
        FederatedContributionVerifier(
            synthetic_round_manifest().to_dict()  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        FederatedContributionVerifier(
            synthetic_round_manifest(),
            policy={"minimum_scoring_cohort": 3},  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"minimum_scoring_cohort": 2},
        {"minimum_scoring_cohort": True},
        {"minimum_scoring_cohort": 3.0},
        {"challenge_tolerance": 0.0},
        {"challenge_tolerance": 0.6},
        {"challenge_tolerance": math.nan},
        {"challenge_tolerance": True},
        {"challenge_severe_drop": 0.01},
        {"challenge_severe_drop": 1.5},
        {"max_challenge_evaluations": 1},
        {"max_challenge_evaluations": 5000},
        {"challenge_set_digest": "placeholder-site-id"},
        {"clipping_policy_digest": "sha256:" + "0" * 63},
        {"require_clipping_evidence": 1},
        {"schema_version": "openmed.training.federated.contribution_policy.v0"},
    ],
)
def test_policy_settings_are_validated(changes: dict[str, object]) -> None:
    with pytest.raises(FederatedContributionError) as caught:
        FederatedContributionPolicy(**changes)  # type: ignore[arg-type]
    assert caught.value.code == "invalid_policy"
    assert "placeholder-site-id" not in str(caught.value)


def test_policy_digest_is_stable_and_binds_every_setting() -> None:
    default = FederatedContributionPolicy()
    assert default.digest == FederatedContributionPolicy().digest
    assert default.to_dict()["schema_version"] == (
        "openmed.training.federated.contribution_policy.v1"
    )
    changed = {
        FederatedContributionPolicy(minimum_scoring_cohort=4).digest,
        FederatedContributionPolicy(challenge_tolerance=0.02).digest,
        FederatedContributionPolicy(challenge_severe_drop=0.1).digest,
        FederatedContributionPolicy(max_challenge_evaluations=10).digest,
        FederatedContributionPolicy(challenge_set_digest=CHALLENGE_DIGEST).digest,
        FederatedContributionPolicy(
            clipping_policy_digest=CLIPPING_POLICY_DIGEST
        ).digest,
        FederatedContributionPolicy(require_clipping_evidence=True).digest,
    }
    assert default.digest not in changed
    assert len(changed) == 7
    severe = FederatedContributionPolicy(challenge_severe_drop=1).challenge_severe_drop
    assert type(severe) is float and severe == 1.0


def test_every_reason_maps_to_a_decision() -> None:
    assert set(FEDERATED_CONTRIBUTION_REASON_DECISIONS) == set(R)
    assert set(FEDERATED_CONTRIBUTION_REASON_DECISIONS.values()) == {
        D.REVIEW,
        D.QUARANTINE,
    }
    with pytest.raises(TypeError):
        FEDERATED_CONTRIBUTION_REASON_DECISIONS[R.EMPTY_UPDATE] = D.ACCEPT  # type: ignore[index]


def test_error_is_rooted_and_keeps_its_code() -> None:
    error = FederatedContributionError("duplicate_site", "a site contributed twice")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "duplicate_site"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored)) == (error.code, str(error))
    assert error.code in FEDERATED_CONTRIBUTION_ERROR_CODES


def test_dense_tensor_satisfies_the_value_protocol() -> None:
    tensor = _tensors(BASE)["adapter.lora_A.weight"]
    assert isinstance(tensor, FederatedValueTensor)
    assert not isinstance(_ValuelessTensor((4, 16)), FederatedValueTensor)


def test_scoring_warns_once_per_process() -> None:
    manifest = synthetic_round_manifest()
    verifier = FederatedContributionVerifier(manifest)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verifier.score(_cohort(manifest))
        verifier.score(_cohort(manifest))
    experimental = [
        item for item in caught if item.category is OpenMedExperimentalWarning
    ]
    assert len(experimental) == 1
