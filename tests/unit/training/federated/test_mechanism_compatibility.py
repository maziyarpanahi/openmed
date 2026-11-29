"""Offline tests for the secure-aggregation mechanism compatibility check.

Every record is a synthetic metadata fixture: no update, site or participant
is involved.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import pickle
from dataclasses import replace

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated.mechanism_compatibility import (
    DEFAULT_FEDERATED_MECHANISM_MATRIX,
    FEDERATED_MECHANISM_ERROR_CODES,
    FEDERATED_MECHANISM_REASON_CODES,
    FederatedAggregationConfiguration,
    FederatedAggregationRule,
    FederatedClippingPlacement,
    FederatedContributionScoring,
    FederatedMechanismCompatibilityError,
    FederatedMechanismMatrix,
    FederatedNoisePlacement,
    FederatedNoiseTrustBoundary,
    FederatedObservation,
    FederatedProtocolCapability,
    FederatedReviewedCombination,
    FederatedSecureAggregationProtocol,
    check_mechanism_compatibility,
    require_mechanism_compatibility,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.robust_aggregate import (
    ROBUST_AGGREGATION_STRATEGIES,
    RobustAggregationConfig,
    RobustAggregationFunction,
)
from openmed.training.federated.round_manifest import FederatedRoundPrivacy
from openmed.training.federated.secure_shares import SecureAggregationParameters
from tests.fixtures.federated_round_manifests import (
    synthetic_round_manifest,
    synthetic_update_policy,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

PROFILE = DEFAULT_FEDERATED_PROTOCOL_PROFILE
MANIFEST = synthetic_round_manifest()
CODEC = "sha256:" + hashlib.sha256(b"synthetic-fixed-point-codec").hexdigest()
MASKED = FederatedSecureAggregationProtocol.PAIRWISE_MASKED_SUM_V1
PLAIN = FederatedSecureAggregationProtocol.NONE
# Pins the v1 matrix: any change to a row, set or flag changes it, so every
# decision recorded under the old matrix stops matching.
REFERENCE_MATRIX_DIGEST = (
    "sha256:666dd1be77700ae8c58ecfb9b36a4b43a297574f4f04d8e2da198337bf13e378"
)
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _masked(**changes: object) -> FederatedAggregationConfiguration:
    values: dict[str, object] = {
        "secure_aggregation": MASKED,
        "aggregation_rule": FederatedAggregationRule.MEAN,
        "clipping": FederatedClippingPlacement.CLIENT,
        "noise": FederatedNoisePlacement.DISTRIBUTED,
        "secure_aggregation_threshold": 10,
        "fixed_point_codec_digest": CODEC,
    }
    values.update(changes)
    return FederatedAggregationConfiguration(**values)  # type: ignore[arg-type]


def _plain(**changes: object) -> FederatedAggregationConfiguration:
    values: dict[str, object] = {
        "secure_aggregation": PLAIN,
        "aggregation_rule": FederatedAggregationRule.MEAN,
        "clipping": FederatedClippingPlacement.CLIENT,
        "noise": FederatedNoisePlacement.CENTRAL,
    }
    values.update(changes)
    return FederatedAggregationConfiguration(**values)  # type: ignore[arg-type]


def _check(configuration: FederatedAggregationConfiguration, **kwargs: object):
    kwargs.setdefault("manifest", MANIFEST)
    kwargs.setdefault("profile", PROFILE)
    return check_mechanism_compatibility(configuration, **kwargs)  # type: ignore[arg-type]


_UNNOISED_MANIFEST = synthetic_round_manifest(
    privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
)
_UNCLIPPED_MANIFEST = synthetic_round_manifest(
    update_policy=synthetic_update_policy(require_clipped=False),
    privacy=FederatedRoundPrivacy(minimum_group_size=10),
)

# Configuration vectors: (name, configuration, manifest, compatible,
# reviewed family or reason codes).
VECTORS = [
    ("masked-mean-distributed", _masked(), MANIFEST, True, "masked-sum"),
    (
        "masked-sum-central",
        _masked(
            aggregation_rule=FederatedAggregationRule.SUM,
            noise=FederatedNoisePlacement.CENTRAL,
        ),
        MANIFEST,
        True,
        "masked-sum",
    ),
    (
        "masked-mean-aggregate-scoring",
        _masked(contribution_scoring=FederatedContributionScoring.AGGREGATE_ONLY),
        MANIFEST,
        True,
        "masked-sum",
    ),
    (
        "masked-mean-unnoised",
        _masked(noise=FederatedNoisePlacement.NONE),
        _UNNOISED_MANIFEST,
        True,
        "masked-sum",
    ),
    (
        "masked-mean-unclipped",
        _masked(
            noise=FederatedNoisePlacement.NONE,
            clipping=FederatedClippingPlacement.NONE,
        ),
        _UNCLIPPED_MANIFEST,
        True,
        "masked-sum",
    ),
    ("plaintext-mean-central", _plain(), MANIFEST, True, "plaintext-sum"),
    (
        "plaintext-trimmed-per-client",
        _plain(
            aggregation_rule=FederatedAggregationRule.COORDINATE_TRIMMED_MEAN,
            contribution_scoring=FederatedContributionScoring.PER_CLIENT,
            clipping=FederatedClippingPlacement.COORDINATOR,
            noise=FederatedNoisePlacement.NONE,
        ),
        _UNNOISED_MANIFEST,
        True,
        "plaintext-robust",
    ),
    (
        "masked-trimmed-mean",
        _masked(
            aggregation_rule=FederatedAggregationRule.COORDINATE_TRIMMED_MEAN,
            noise=FederatedNoisePlacement.NONE,
        ),
        _UNNOISED_MANIFEST,
        False,
        ("individual_updates_unavailable",),
    ),
    (
        "masked-per-client-scoring",
        _masked(contribution_scoring=FederatedContributionScoring.PER_CLIENT),
        MANIFEST,
        False,
        ("individual_updates_unavailable",),
    ),
    (
        "masked-coordinator-clipping",
        _masked(clipping=FederatedClippingPlacement.COORDINATOR),
        MANIFEST,
        False,
        ("individual_updates_unavailable",),
    ),
    (
        "masked-norm-clipped-central",
        _masked(
            aggregation_rule=FederatedAggregationRule.NORM_CLIPPED_MEAN,
            noise=FederatedNoisePlacement.CENTRAL,
        ),
        MANIFEST,
        False,
        ("individual_updates_unavailable", "noise_requires_sum_aggregation"),
    ),
    (
        "plaintext-distributed-noise",
        _plain(noise=FederatedNoisePlacement.DISTRIBUTED),
        MANIFEST,
        False,
        ("masking_required",),
    ),
    (
        "plaintext-norm-clipped-central",
        _plain(aggregation_rule=FederatedAggregationRule.NORM_CLIPPED_MEAN),
        MANIFEST,
        False,
        ("noise_requires_sum_aggregation",),
    ),
    (
        "noise-without-clipping",
        _plain(clipping=FederatedClippingPlacement.NONE),
        MANIFEST,
        False,
        ("declared_clipping_unplaced", "noise_requires_clipping"),
    ),
    (
        "declared-noise-unplaced",
        _masked(noise=FederatedNoisePlacement.NONE),
        MANIFEST,
        False,
        ("declared_noise_unplaced",),
    ),
    (
        "noise-not-declared",
        _masked(),
        _UNNOISED_MANIFEST,
        False,
        ("noise_not_declared",),
    ),
    (
        "clipping-not-declared",
        _masked(noise=FederatedNoisePlacement.NONE),
        _UNCLIPPED_MANIFEST,
        False,
        ("clipping_not_declared",),
    ),
    (
        "masked-without-threshold",
        _masked(secure_aggregation_threshold=None),
        MANIFEST,
        False,
        ("threshold_required",),
    ),
    (
        "masked-weakened-quorum",
        _masked(secure_aggregation_threshold=9),
        MANIFEST,
        False,
        ("quorum_weakened",),
    ),
    (
        "masked-threshold-above-cohort",
        _masked(secure_aggregation_threshold=51),
        MANIFEST,
        False,
        ("threshold_exceeds_cohort",),
    ),
    (
        "masked-without-codec",
        _masked(fixed_point_codec_digest=None),
        MANIFEST,
        False,
        ("fixed_point_codec_required",),
    ),
    (
        "plaintext-with-threshold-and-codec",
        _plain(secure_aggregation_threshold=10, fixed_point_codec_digest=CODEC),
        MANIFEST,
        False,
        ("codec_without_masking", "threshold_without_masking"),
    ),
    (
        "plaintext-robust-aggregate-scoring",
        _plain(
            aggregation_rule=FederatedAggregationRule.COORDINATE_TRIMMED_MEAN,
            contribution_scoring=FederatedContributionScoring.AGGREGATE_ONLY,
            noise=FederatedNoisePlacement.NONE,
        ),
        _UNNOISED_MANIFEST,
        False,
        ("combination_not_reviewed",),
    ),
]


@pytest.mark.parametrize(
    ("name", "configuration", "manifest", "compatible", "expected"),
    VECTORS,
    ids=[vector[0] for vector in VECTORS],
)
def test_configuration_vectors(
    name: str,
    configuration: FederatedAggregationConfiguration,
    manifest: object,
    compatible: bool,
    expected: object,
) -> None:
    decision = _check(configuration, manifest=manifest)
    assert decision.compatible is compatible
    assert decision.configuration_digest == configuration.digest
    assert decision.matrix_digest == REFERENCE_MATRIX_DIGEST
    assert decision.manifest_digest == manifest.digest  # type: ignore[attr-defined]
    assert decision.profile_digest == PROFILE.digest
    assert set(decision.reason_codes) <= FEDERATED_MECHANISM_REASON_CODES
    if compatible:
        assert decision.findings == ()
        assert decision.reviewed_combination == expected
    else:
        assert decision.reason_codes == expected
        assert decision.reviewed_combination is None


def test_reference_matrix_digest_is_pinned() -> None:
    assert DEFAULT_FEDERATED_MECHANISM_MATRIX.digest == REFERENCE_MATRIX_DIGEST


def test_decisions_bind_exact_versions() -> None:
    first = _check(_masked())
    assert first.digest == _check(_masked()).digest
    assert json.loads(first.to_json())["schema_version"] == (
        "openmed.training.federated.mechanism_decision.v1"
    )
    for other in (
        _check(_masked(secure_aggregation_threshold=11)),
        _check(_masked(fixed_point_codec_digest="sha256:" + "d" * 64)),
        _check(
            _masked(),
            manifest=synthetic_round_manifest(expected_metrics=("direct_id_recall",)),
        ),
    ):
        assert other.compatible
        assert other.digest != first.digest


def test_findings_name_the_mechanism_that_cannot_see_its_inputs() -> None:
    decision = _check(
        _masked(
            aggregation_rule=FederatedAggregationRule.COORDINATE_TRIMMED_MEAN,
            contribution_scoring=FederatedContributionScoring.PER_CLIENT,
            noise=FederatedNoisePlacement.NONE,
        ),
        manifest=_UNNOISED_MANIFEST,
    )
    assert [finding.to_dict() for finding in decision.findings] == [
        {
            "code": "individual_updates_unavailable",
            "subject": "aggregation_rule:coordinate_trimmed_mean",
        },
        {
            "code": "individual_updates_unavailable",
            "subject": "contribution_scoring:per_client",
        },
    ]


def test_noise_trust_boundary_follows_the_placement() -> None:
    assert _check(_masked()).noise_trust_boundary is (
        FederatedNoiseTrustBoundary.COORDINATOR_AND_RELEASE
    )
    assert _check(_plain()).noise_trust_boundary is (
        FederatedNoiseTrustBoundary.RELEASE_ONLY
    )
    assert (
        _check(
            _masked(noise=FederatedNoisePlacement.NONE), manifest=_UNNOISED_MANIFEST
        ).noise_trust_boundary
        is None
    )


# A separately reviewed protocol operation -------------------------------


def _matrix_with_secure_trimmed_mean() -> FederatedMechanismMatrix:
    default = DEFAULT_FEDERATED_MECHANISM_MATRIX
    masked = replace(
        default.protocol(MASKED),
        secure_operations=frozenset({"aggregation_rule:coordinate_trimmed_mean"}),
    )
    reviewed = default.reviewed + (
        FederatedReviewedCombination(
            combination_id="masked-secure-trimmed-mean",
            protocol=MASKED,
            aggregation_rules=frozenset(
                {FederatedAggregationRule.COORDINATE_TRIMMED_MEAN}
            ),
            contribution_scoring=frozenset({FederatedContributionScoring.NONE}),
            clipping=frozenset({FederatedClippingPlacement.CLIENT}),
            noise=frozenset({FederatedNoisePlacement.NONE}),
        ),
    )
    return FederatedMechanismMatrix(
        protocols=(default.protocol(PLAIN), masked),
        requirements=default.requirements,
        reviewed=reviewed,
    )


def test_only_a_matrix_with_a_reviewed_secure_operation_admits_it() -> None:
    configuration = _masked(
        aggregation_rule=FederatedAggregationRule.COORDINATE_TRIMMED_MEAN,
        noise=FederatedNoisePlacement.NONE,
    )
    rejected = _check(configuration, manifest=_UNNOISED_MANIFEST)
    assert rejected.reason_codes == ("individual_updates_unavailable",)
    matrix = _matrix_with_secure_trimmed_mean()
    admitted = _check(configuration, manifest=_UNNOISED_MANIFEST, matrix=matrix)
    assert admitted.compatible
    assert admitted.reviewed_combination == "masked-secure-trimmed-mean"
    assert admitted.matrix_digest == matrix.digest != REFERENCE_MATRIX_DIGEST
    # The operation does not extend to other robust rules.
    clipped = _check(
        replace(
            configuration, aggregation_rule=FederatedAggregationRule.NORM_CLIPPED_MEAN
        ),
        manifest=_UNNOISED_MANIFEST,
        matrix=matrix,
    )
    assert clipped.reason_codes == ("individual_updates_unavailable",)


# Compatibility never weakens anything implicitly ------------------------


def _all_configurations(
    protocol: FederatedSecureAggregationProtocol,
) -> list[FederatedAggregationConfiguration]:
    masked = protocol is MASKED
    return [
        FederatedAggregationConfiguration(
            secure_aggregation=protocol,
            aggregation_rule=rule,
            contribution_scoring=scoring,
            clipping=clipping,
            noise=noise,
            secure_aggregation_threshold=threshold if masked else None,
            fixed_point_codec_digest=CODEC if masked else None,
        )
        for rule, scoring, clipping, noise, threshold in itertools.product(
            FederatedAggregationRule,
            FederatedContributionScoring,
            FederatedClippingPlacement,
            FederatedNoisePlacement,
            (2, 9, 10, 50),
        )
    ]


@pytest.mark.parametrize("protocol", list(FederatedSecureAggregationProtocol))
@pytest.mark.parametrize(
    "manifest",
    [MANIFEST, _UNNOISED_MANIFEST, _UNCLIPPED_MANIFEST],
    ids=["noised", "unnoised", "unclipped"],
)
def test_no_admitted_combination_needs_hidden_observations(
    protocol: FederatedSecureAggregationProtocol, manifest: object
) -> None:
    matrix = DEFAULT_FEDERATED_MECHANISM_MATRIX
    capability = matrix.protocol(protocol)
    for configuration in _all_configurations(protocol):
        before = configuration.to_dict()
        decision = _check(configuration, manifest=manifest)
        assert configuration.to_dict() == before
        assert decision.configuration_digest == configuration.digest
        if not decision.compatible:
            continue
        for key in configuration.mechanism_keys():
            assert matrix.requirement(key).observations <= capability.observations
        if protocol is MASKED:
            assert (
                FederatedObservation.INDIVIDUAL_UPDATES not in capability.observations
            )
            assert configuration.secure_aggregation_threshold >= 10  # type: ignore[operator]
            assert decision.reviewed_combination == "masked-sum"
        else:
            assert configuration.noise is not FederatedNoisePlacement.DISTRIBUTED
            assert decision.reviewed_combination in {
                "plaintext-sum",
                "plaintext-robust",
            }
        if configuration.noise is not FederatedNoisePlacement.NONE:
            assert configuration.aggregation_rule in {
                FederatedAggregationRule.SUM,
                FederatedAggregationRule.MEAN,
            }
            assert configuration.clipping is not FederatedClippingPlacement.NONE


def test_masked_per_client_strategy_is_never_admitted_by_dropping_masking() -> None:
    configuration = _masked(
        aggregation_rule=FederatedAggregationRule.COORDINATE_TRIMMED_MEAN,
        noise=FederatedNoisePlacement.NONE,
    )
    decision = _check(configuration, manifest=_UNNOISED_MANIFEST)
    assert not decision.compatible
    assert configuration.secure_aggregation is MASKED
    # The decision suggests no alternative configuration to fall back to.
    assert not (set(decision.to_dict()) & set(configuration.to_dict())) - {
        "schema_version"
    }
    plaintext = replace(
        configuration,
        secure_aggregation=PLAIN,
        secure_aggregation_threshold=None,
        fixed_point_codec_digest=None,
    )
    assert _check(plaintext, manifest=_UNNOISED_MANIFEST).compatible
    assert plaintext.digest != decision.configuration_digest


def test_secure_aggregation_parameters_must_match_the_round_and_threshold() -> None:
    parameters = SecureAggregationParameters.from_round_manifest(
        MANIFEST, modulus_bits=32
    )
    assert _check(_masked(), secure_aggregation=parameters).compatible
    stricter = SecureAggregationParameters.from_round_manifest(
        MANIFEST, modulus_bits=32, threshold=12
    )
    assert _check(_masked(), secure_aggregation=stricter).reason_codes == (
        "parameters_mismatch",
    )
    assert _check(
        _masked(secure_aggregation_threshold=12), secure_aggregation=stricter
    ).compatible
    other_round = SecureAggregationParameters.from_round_manifest(
        synthetic_round_manifest(round_index=1, previous_manifest_digest=CODEC),
        modulus_bits=32,
    )
    assert _check(_masked(), secure_aggregation=other_round).reason_codes == (
        "parameters_mismatch",
    )
    assert (
        "parameters_mismatch"
        in _check(_plain(), secure_aggregation=parameters).reason_codes
    )


# Profile binding --------------------------------------------------------


def test_profile_must_be_the_manifests_and_allow_the_mechanisms() -> None:
    narrow = FederatedProtocolProfile(
        protocol_version=PROFILE.protocol_version,
        mechanisms=tuple(
            mechanism
            for mechanism in FederatedMechanism
            if mechanism is not FederatedMechanism.GAUSSIAN_DP_NOISE
        ),
        round_phases=PROFILE.round_phases,
        trust_assumptions=PROFILE.trust_assumptions,
        threats=PROFILE.threats,
    )
    assert _check(_masked(), profile=narrow).reason_codes == (
        "profile_disallows_mechanism",
        "profile_mismatch",
    )
    manifest = synthetic_round_manifest(protocol_profile_digest=narrow.digest)
    decision = _check(_masked(), manifest=manifest, profile=narrow)
    assert [finding.to_dict() for finding in decision.findings] == [
        {"code": "profile_disallows_mechanism", "subject": "gaussian_dp_noise"}
    ]


# Fail-closed entry point and errors -------------------------------------


def test_require_fails_closed_with_reason_codes() -> None:
    assert require_mechanism_compatibility(
        _masked(), manifest=MANIFEST, profile=PROFILE
    ).compatible
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        require_mechanism_compatibility(
            _masked(contribution_scoring=FederatedContributionScoring.PER_CLIENT),
            manifest=MANIFEST,
            profile=PROFILE,
        )
    assert error.value.code == "incompatible_mechanisms"
    assert error.value.reason_codes == ("individual_updates_unavailable",)
    assert isinstance(error.value, ValueError)
    assert isinstance(error.value, OpenMedError)
    clone = pickle.loads(pickle.dumps(error.value))
    assert (clone.code, clone.reason_codes, str(clone)) == (
        error.value.code,
        error.value.reason_codes,
        str(error.value),
    )


def test_arguments_of_the_wrong_type_are_refused() -> None:
    with pytest.raises(TypeError):
        _check(_masked().to_dict())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _check(_masked(), manifest=MANIFEST.to_dict())
    with pytest.raises(TypeError):
        _check(_masked(), profile=PROFILE.to_dict())
    with pytest.raises(TypeError):
        _check(_masked(), matrix=DEFAULT_FEDERATED_MECHANISM_MATRIX.to_dict())
    with pytest.raises(TypeError):
        _check(_masked(), secure_aggregation=object())


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"secure_aggregation": "secure_median"}, "invalid_configuration"),
        ({"aggregation_rule": "bulyan"}, "invalid_configuration"),
        ({"clipping": True}, "invalid_configuration"),
        ({"noise": "local"}, "invalid_configuration"),
        ({"secure_aggregation_threshold": 1}, "invalid_configuration"),
        ({"secure_aggregation_threshold": True}, "invalid_configuration"),
        ({"fixed_point_codec_digest": "sha256:xyz"}, "invalid_configuration"),
        (
            {
                "schema_version": "openmed.training.federated.aggregation_configuration.v2"
            },
            "unsupported_schema",
        ),
    ],
)
def test_malformed_configurations_are_rejected(
    changes: dict[str, object], code: str
) -> None:
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        _masked(**changes)
    assert error.value.code == code
    assert error.value.code in FEDERATED_MECHANISM_ERROR_CODES


def test_configuration_json_round_trips_strictly() -> None:
    configuration = _masked()
    text = configuration.to_json()
    assert FederatedAggregationConfiguration.from_json(text) == configuration
    payload = json.loads(text)
    for marker in _MARKERS:
        tampered = dict(payload, **{marker: "x"})
        with pytest.raises(FederatedMechanismCompatibilityError) as error:
            FederatedAggregationConfiguration.from_dict(tampered)
        assert error.value.code == "invalid_configuration"
        assert marker not in str(error.value)
    for marker in _MARKERS:
        with pytest.raises(FederatedMechanismCompatibilityError) as error:
            FederatedAggregationConfiguration.from_dict(
                dict(payload, aggregation_rule=marker)
            )
        assert marker not in str(error.value)
    for bad in ('{"a": 1, "a": 2}', '{"a": 1.5}', "[NaN]", "{", None):
        with pytest.raises(FederatedMechanismCompatibilityError) as error:
            FederatedAggregationConfiguration.from_json(bad)  # type: ignore[arg-type]
        assert error.value.code == "invalid_json"


def test_decision_records_carry_only_controlled_tokens_and_digests() -> None:
    decision = _check(
        _masked(
            aggregation_rule=FederatedAggregationRule.NORM_CLIPPED_MEAN,
            secure_aggregation_threshold=5,
            fixed_point_codec_digest=None,
        )
    )
    payload = decision.to_dict()
    assert set(payload) == {
        "schema_version",
        "compatible",
        "findings",
        "reviewed_combination",
        "noise_trust_boundary",
        "configuration_digest",
        "matrix_digest",
        "manifest_digest",
        "profile_digest",
    }
    text = decision.to_json()
    assert "5" not in json.dumps(payload["findings"])
    assert all(marker not in text for marker in _MARKERS)


# Matrix validation ------------------------------------------------------


def test_matrix_rows_are_complete_and_well_formed() -> None:
    default = DEFAULT_FEDERATED_MECHANISM_MATRIX
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        FederatedMechanismMatrix(
            protocols=(default.protocol(PLAIN),),
            requirements=default.requirements,
            reviewed=default.reviewed,
        )
    assert error.value.code == "invalid_matrix"
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        FederatedMechanismMatrix(
            protocols=default.protocols,
            requirements=default.requirements[1:],
            reviewed=default.reviewed,
        )
    assert error.value.code == "invalid_matrix"
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        FederatedMechanismMatrix(
            protocols=default.protocols,
            requirements=default.requirements,
            reviewed=default.reviewed + default.reviewed[:1],
        )
    assert error.value.code == "invalid_matrix"
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        FederatedProtocolCapability(
            protocol=MASKED,
            observations=frozenset({FederatedObservation.INDIVIDUAL_UPDATES}),
            masks_individual_updates=True,
        )
    assert error.value.code == "invalid_matrix"
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        replace(default.protocol(MASKED), secure_operations=frozenset({"krum"}))
    assert error.value.code == "invalid_matrix"


def test_default_matrix_declares_the_information_access_of_each_protocol() -> None:
    masked = DEFAULT_FEDERATED_MECHANISM_MATRIX.protocol(MASKED)
    plain = DEFAULT_FEDERATED_MECHANISM_MATRIX.protocol(PLAIN)
    assert masked.masks_individual_updates and masked.requires_fixed_point_codec
    assert masked.observations == {
        FederatedObservation.AGGREGATE_SUM,
        FederatedObservation.CONTRIBUTOR_COUNT,
    }
    assert masked.secure_operations == frozenset()
    assert FederatedObservation.INDIVIDUAL_UPDATES in plain.observations
    assert not plain.masks_individual_updates
    assert masked.trust_assumptions <= set(PROFILE.trust_assumptions)


# Rules without an implementation are not offered -------------------------


def test_every_aggregation_rule_token_has_an_implementation() -> None:
    tokens = {rule.value for rule in FederatedAggregationRule}
    assert tokens == {"sum", "mean", *ROBUST_AGGREGATION_STRATEGIES}
    for strategy in ROBUST_AGGREGATION_STRATEGIES:
        function = RobustAggregationFunction(RobustAggregationConfig(strategy, 1))
        assert FederatedAggregationRule(function.rule_id).value == strategy
    keys = {row.mechanism for row in DEFAULT_FEDERATED_MECHANISM_MATRIX.requirements}
    assert {key for key in keys if key.startswith("aggregation_rule:")} == {
        f"aggregation_rule:{token}" for token in tokens
    }


@pytest.mark.parametrize("token", ["coordinate_median", "krum", "multi_krum"])
def test_unimplemented_robust_rules_are_refused(token: str) -> None:
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        _plain(aggregation_rule=token, noise=FederatedNoisePlacement.NONE)
    assert error.value.code == "invalid_configuration"
    payload = json.loads(_plain().to_json())
    payload["aggregation_rule"] = token
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        FederatedAggregationConfiguration.from_json(json.dumps(payload))
    assert error.value.code == "invalid_configuration"
    assert token not in str(error.value)
    with pytest.raises(FederatedMechanismCompatibilityError) as error:
        replace(
            DEFAULT_FEDERATED_MECHANISM_MATRIX.protocol(MASKED),
            secure_operations=frozenset({f"aggregation_rule:{token}"}),
        )
    assert error.value.code == "invalid_matrix"
