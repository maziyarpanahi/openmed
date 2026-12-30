"""Offline tests for the declared federated differential-privacy mechanism.

Every update is a synthetic float vector, every record a synthetic fixture,
and every noise draw comes from a seeded test-only source unless a test checks
operational randomness. Accountants are in-memory fakes that record exactly
what they are charged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import random
from dataclasses import dataclass, field
from fractions import Fraction
from importlib.util import find_spec
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.risk.differential_privacy import gaussian_privacy_delta
from openmed.training.federated.dp_mechanism import (
    DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY,
    FEDERATED_DP_ERROR_CODES,
    FederatedClippingAttestation,
    FederatedDpAccountingCharge,
    FederatedDpAdjacency,
    FederatedDpDeclaration,
    FederatedDpError,
    FederatedDpMechanism,
    FederatedDpPlacement,
    FederatedDpPrivacyUnit,
    FederatedDpRandomness,
    FederatedDpSampling,
    FederatedDpShareReceipt,
    _distributed_epsilon,
    distributed_noise_headroom,
)
from openmed.training.federated.fixed_point import discrete_gaussian_noise_headroom
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.round_manifest import FederatedRoundPrivacy
from openmed.training.federated.secure_shares import (
    SecureAggregationClient,
    SecureAggregationCoordinator,
    SecureAggregationParameters,
    UnmaskRequest,
)
from openmed.training.federated.update_clipping import (
    FederatedClippingPolicy,
    FederatedClippingReport,
    clip_federated_update,
)
from openmed.training.federated_participant_sampling import (
    ParticipantSamplingDeclaration,
    ParticipantSelectionMode,
    ParticipantSelectionProcedure,
    ParticipationDisclosure,
    PoissonParticipantSelector,
    SeededTestRandom,
    declare_unsampled_round,
)
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)
requires_cryptography = pytest.mark.skipif(
    find_spec("cryptography") is None,
    reason='requires the cryptography package from "openmed[federated]"',
)

PROFILE = DEFAULT_FEDERATED_PROTOCOL_PROFILE
MANIFEST = synthetic_round_manifest()  # C = 1.0, z = 1.1, eps 8, delta 1e-6
LENGTH = 128
CLIP_DIGEST = "sha256:" + hashlib.sha256(b"synthetic-clipping-report").hexdigest()
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _code(error: pytest.ExceptionInfo[FederatedDpError]) -> str:
    assert error.value.code in FEDERATED_DP_ERROR_CODES
    return error.value.code


def _declaration(**changes: object) -> FederatedDpDeclaration:
    values: dict[str, object] = {
        "privacy_unit": FederatedDpPrivacyUnit.CLIENT,
        "adjacency": FederatedDpAdjacency.ADD_REMOVE,
        "sampling": FederatedDpSampling.POISSON,
        "sampling_rate": 0.25,
        "placement": FederatedDpPlacement.CENTRAL,
    }
    values.update(changes)
    return FederatedDpDeclaration(**values)  # type: ignore[arg-type]


def _distributed(**changes: object) -> FederatedDpDeclaration:
    values: dict[str, object] = {
        "placement": FederatedDpPlacement.DISTRIBUTED,
        "minimum_noise_contributors": 10,
    }
    values.update(changes)
    return _declaration(**values)


def _clipping(count: int = 10, norm: float = 1.0) -> FederatedClippingAttestation:
    return FederatedClippingAttestation(
        clipping_norm=norm, clipped_updates=count, evidence_digest=CLIP_DIGEST
    )


@dataclass
class _Report:
    epsilon: float
    delta: float


@dataclass
class RecordingAccountant:
    """Unsampled Gaussian Renyi accountant that records every charge."""

    delta: float = 1e-6
    charges: list[FederatedDpAccountingCharge] = field(default_factory=list)

    def charge(self, charge: FederatedDpAccountingCharge) -> _Report:
        self.charges.append(charge)
        orders = (2, 4, 8, 16, 32, 64)
        epsilon = min(
            sum(order / (2 * item.noise_multiplier**2) for item in self.charges)
            + math.log(1 / self.delta) / (order - 1)
            for order in orders
        )
        return _Report(epsilon=epsilon, delta=self.delta)


class RefusingAccountant:
    def charge(self, charge: FederatedDpAccountingCharge) -> _Report:
        raise RuntimeError("synthetic budget exhausted")


_ELIGIBLE = tuple(f"rp-{index:02d}" for index in range(40))
_UNDISCLOSED = ParticipationDisclosure(
    ledger_discloses_participation=False, status_discloses_participation=False
)


def _poisson_sampling(
    rate: float = 0.25,
    *,
    round_index: int = 0,
    disclosure: ParticipationDisclosure = _UNDISCLOSED,
    test_mode: bool = False,
) -> ParticipantSamplingDeclaration:
    """Return a secret Poisson selection declaration (#3848) for one round."""

    selector = (
        PoissonParticipantSelector(
            rate, mode=ParticipantSelectionMode.TEST, rng=SeededTestRandom(5)
        )
        if test_mode
        else PoissonParticipantSelector(rate)
    )
    return selector.select(
        round_index=round_index, eligible_pseudonyms=_ELIGIBLE, disclosure=disclosure
    ).declaration


# One declaration per run, so mechanisms built from the same records agree.
SAMPLING = _poisson_sampling()


def _central(**kwargs: Any) -> FederatedDpMechanism:
    kwargs.setdefault("profile", PROFILE)
    kwargs.setdefault("declaration", _declaration())
    declaration = kwargs["declaration"]
    if (
        declaration.sampling is FederatedDpSampling.POISSON
        and declaration.placement is FederatedDpPlacement.CENTRAL
    ):
        kwargs.setdefault(
            "participant_sampling",
            SAMPLING
            if declaration.sampling_rate == 0.25
            else _poisson_sampling(declaration.sampling_rate),
        )
    manifest = kwargs.pop("manifest", MANIFEST)
    return FederatedDpMechanism.from_round_manifest(manifest, **kwargs)


# Declaration ------------------------------------------------------------


def test_record_level_protection_is_refused() -> None:
    with pytest.raises(FederatedDpError) as error:
        _declaration(privacy_unit=FederatedDpPrivacyUnit.RECORD)
    assert _code(error) == "unsupported_privacy_unit"


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"sampling": FederatedDpSampling.FIXED_SIZE}, "unsupported_sampling"),
        (
            {"sampling": FederatedDpSampling.FULL_PARTICIPATION, "sampling_rate": 0.5},
            "invalid_declaration",
        ),
        ({"sampling_rate": 0.0}, "invalid_declaration"),
        ({"sampling_rate": 1.5}, "invalid_declaration"),
        ({"sampling_rate": math.nan}, "invalid_declaration"),
        ({"sampling_rate": True}, "invalid_declaration"),
        ({"adjacency": "bounded"}, "invalid_declaration"),
        ({"placement": "local"}, "invalid_declaration"),
        ({"placement": "none"}, "invalid_declaration"),
        ({"placement": FederatedDpPlacement.NONE}, "invalid_declaration"),
        ({"minimum_noise_contributors": 3}, "invalid_declaration"),
        (
            {"placement": FederatedDpPlacement.DISTRIBUTED},
            "invalid_declaration",
        ),
        (
            {
                "placement": FederatedDpPlacement.DISTRIBUTED,
                "minimum_noise_contributors": 0,
            },
            "invalid_declaration",
        ),
        (
            {"schema_version": "openmed.training.federated.dp_declaration.v2"},
            "unsupported_schema",
        ),
    ],
)
def test_unsupported_declarations_are_rejected(
    changes: dict[str, object], code: str
) -> None:
    with pytest.raises(FederatedDpError) as error:
        _declaration(**changes)
    assert _code(error) == code


def test_placement_is_the_mechanism_compatibility_enum() -> None:
    from openmed.training.federated import mechanism_compatibility

    assert mechanism_compatibility.FederatedDpPlacement is FederatedDpPlacement
    assert {item.value for item in FederatedDpPlacement} == {
        "none",
        "central",
        "distributed",
    }
    declaration = _distributed()
    configuration = mechanism_compatibility.FederatedAggregationConfiguration(
        secure_aggregation="pairwise_masked_sum_v1",
        aggregation_rule="mean",
        clipping="client",
        noise=declaration.placement,
        secure_aggregation_threshold=10,
        fixed_point_codec_digest=CLIP_DIGEST,
    )
    assert configuration.noise is declaration.placement
    assert _declaration(placement="central").placement is FederatedDpPlacement.CENTRAL


def test_declaration_json_round_trips_strictly() -> None:
    declaration = _distributed()
    assert FederatedDpDeclaration.from_json(declaration.to_json()) == declaration
    assert FederatedDpDeclaration.from_json(declaration.to_json()).digest == (
        declaration.digest
    )
    payload = json.loads(declaration.to_json())
    payload["seed"] = 7
    with pytest.raises(FederatedDpError) as error:
        FederatedDpDeclaration.from_json(json.dumps(payload))
    assert _code(error) == "invalid_declaration"
    for bad in ('{"a": 1, "a": 2}', "[NaN]", "{", 3):
        with pytest.raises(FederatedDpError) as error:
            FederatedDpDeclaration.from_json(bad)  # type: ignore[arg-type]
        assert _code(error) == "invalid_json"


# Calibration reference vectors ------------------------------------------


@pytest.mark.parametrize(
    ("adjacency", "sampling", "rate", "sensitivity", "stddev", "charged_rate"),
    [
        (
            FederatedDpAdjacency.ADD_REMOVE,
            FederatedDpSampling.POISSON,
            0.25,
            1.0,
            1.1,
            0.25,
        ),
        (
            FederatedDpAdjacency.REPLACE_ONE,
            FederatedDpSampling.POISSON,
            0.25,
            2.0,
            2.2,
            0.25,
        ),
        (
            FederatedDpAdjacency.ADD_REMOVE,
            FederatedDpSampling.FULL_PARTICIPATION,
            1.0,
            1.0,
            1.1,
            1.0,
        ),
    ],
)
def test_reference_vectors_scale_noise_and_the_accountant_charge(
    adjacency: FederatedDpAdjacency,
    sampling: FederatedDpSampling,
    rate: float,
    sensitivity: float,
    stddev: float,
    charged_rate: float,
) -> None:
    mechanism = _central(
        declaration=_declaration(
            adjacency=adjacency, sampling=sampling, sampling_rate=rate
        )
    )
    assert mechanism.l2_sensitivity == sensitivity
    assert mechanism.noise_stddev == stddev
    assert mechanism.effective_noise_multiplier == 1.1
    charge = mechanism.accounting_charge()
    assert charge.renyi_round() == {
        "round_index": 0,
        "sampling_rate": charged_rate,
        "clipping_norm": sensitivity,
        "noise_multiplier": 1.1,
    }
    assert charge.placement is FederatedDpPlacement.CENTRAL
    assert charge.privacy_unit is FederatedDpPrivacyUnit.CLIENT
    assert charge.mechanism_digest == mechanism.digest


@dataclass(frozen=True)
class _Encoding:
    """A FixedPointCodec-shaped stand-in (#3689) for this branch's tests."""

    digest: str
    parameters_digest: str
    modulus_bits: int
    vector_length: int
    fractional_bits: int
    clipping_norm: float | None
    l2_rounding_inflation: float
    noise_headroom: int

    def encode(self, values: list[float]) -> tuple[int, ...]:
        mask = (1 << self.modulus_bits) - 1
        return tuple(
            round(math.ldexp(value, self.fractional_bits)) & mask for value in values
        )

    def decode(self, residues: tuple[int, ...]) -> tuple[float, ...]:
        modulus = 1 << self.modulus_bits
        return tuple(
            math.ldexp(
                item - modulus if item >= modulus // 2 else item, -self.fractional_bits
            )
            for item in residues
        )


def _encoding(
    parameters: SecureAggregationParameters | None = None, **changes: object
) -> _Encoding:
    parameters = parameters or _parameters()
    values: dict[str, object] = {
        "digest": "sha256:" + hashlib.sha256(b"synthetic-codec").hexdigest(),
        "parameters_digest": parameters.digest,
        "modulus_bits": parameters.modulus_bits,
        "vector_length": LENGTH,
        "fractional_bits": 16,
        "clipping_norm": 1.0,
        "l2_rounding_inflation": math.sqrt(LENGTH) * 2.0**-17,
        "noise_headroom": 1 << 24,
    }
    values.update(changes)
    return _Encoding(**values)  # type: ignore[arg-type]


def _parameters(**changes: object) -> SecureAggregationParameters:
    return SecureAggregationParameters.from_round_manifest(
        MANIFEST,
        modulus_bits=changes.pop("modulus_bits", 32),
        **changes,  # type: ignore[arg-type]
    )


def test_encoding_inflation_raises_sensitivity_and_noise() -> None:
    encoding = _encoding()
    mechanism = _central(encoding=encoding)
    inflation = encoding.l2_rounding_inflation
    assert Fraction(mechanism.l2_sensitivity) >= 1 + Fraction(inflation)
    assert mechanism.l2_sensitivity == pytest.approx(1 + inflation, rel=1e-15)
    assert Fraction(mechanism.noise_stddev) >= Fraction(1.1) * Fraction(
        mechanism.l2_sensitivity
    )
    assert mechanism.accounting_charge().noise_multiplier == 1.1
    assert mechanism.digest != _central().digest


def test_central_calibration_meets_the_round_target() -> None:
    mechanism = _central()
    # The exact Gaussian profile at the effective multiplier meets the target.
    assert gaussian_privacy_delta(1.1, 1.0, 8.0) <= 1e-6
    weak = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(
            minimum_group_size=10,
            clipping_norm=1.0,
            noise_multiplier=0.5,
            target_epsilon=1.0,
            target_delta=1e-6,
        )
    )
    with pytest.raises(FederatedDpError) as error:
        _central(manifest=weak)
    assert _code(error) == "noise_below_target"
    assert mechanism.share_variance is None


def test_distributed_calibration_follows_the_summed_discrete_bound() -> None:
    parameters = _parameters()
    encoding = _encoding(parameters)
    mechanism = _central(
        declaration=_distributed(),
        encoding=encoding,
        secure_aggregation=parameters,
    )
    integer_sensitivity = math.ldexp(mechanism.l2_sensitivity, 16)
    # The L2 bound is rounded up to an integer number of grid units.
    assert integer_sensitivity == math.ceil(math.ldexp(1.0 + 2.0**-17 * 128**0.5, 16))
    expected = Fraction(1.1) ** 2 * Fraction(integer_sensitivity) ** 2 / 10
    assert mechanism.share_variance == expected
    # tau underflows for shares this large, so epsilon is 1 / z rounded up.
    assert mechanism.effective_noise_multiplier < 1.1
    assert mechanism.effective_noise_multiplier == pytest.approx(1.1, rel=1e-12)
    charge = mechanism.accounting_charge()
    # The coordinator sees who took part: no sampling amplification.
    assert charge.sampling_rate == 1.0
    assert charge.noise_multiplier == mechanism.effective_noise_multiplier


def test_single_share_matches_the_discrete_gaussian_bound() -> None:
    parameters = _parameters(threshold=10)
    mechanism = _central(
        declaration=_distributed(minimum_noise_contributors=1),
        encoding=_encoding(parameters, noise_headroom=1 << 26),
        secure_aggregation=parameters,
    )
    # With one share there is no tau term: epsilon is sensitivity / sigma.
    assert mechanism.effective_noise_multiplier == pytest.approx(1.1, rel=1e-12)


def test_small_noise_shares_are_refused() -> None:
    parameters = _parameters()
    manifest = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(
            minimum_group_size=10,
            clipping_norm=1e-6,
            noise_multiplier=1.1,
            target_epsilon=8.0,
            target_delta=1e-6,
        )
    )
    tiny_parameters = SecureAggregationParameters.from_round_manifest(
        manifest, modulus_bits=32
    )
    with pytest.raises(FederatedDpError) as error:
        FederatedDpMechanism.from_round_manifest(
            manifest,
            profile=PROFILE,
            declaration=_distributed(),
            encoding=_encoding(
                tiny_parameters,
                clipping_norm=1e-6,
                fractional_bits=0,
                l2_rounding_inflation=0.0,
            ),
            secure_aggregation=tiny_parameters,
        )
    assert _code(error) == "share_parameter_too_small"
    assert parameters.digest != tiny_parameters.digest


# Refusals before any noise ----------------------------------------------


def test_missing_noise_or_clipping_declarations_are_refused() -> None:
    unnoised = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    with pytest.raises(FederatedDpError) as error:
        _central(manifest=unnoised)
    assert _code(error) == "noise_not_declared"


def test_profile_must_match_and_allow_noise() -> None:
    narrow = FederatedProtocolProfile(
        protocol_version=PROFILE.protocol_version,
        mechanisms=tuple(
            item
            for item in FederatedMechanism
            if item is not FederatedMechanism.GAUSSIAN_DP_NOISE
        ),
        round_phases=PROFILE.round_phases,
        trust_assumptions=PROFILE.trust_assumptions,
        threats=PROFILE.threats,
    )
    with pytest.raises(FederatedDpError) as error:
        _central(profile=narrow)
    assert _code(error) == "profile_mismatch"
    with pytest.raises(FederatedDpError) as error:
        _central(
            profile=narrow,
            manifest=synthetic_round_manifest(protocol_profile_digest=narrow.digest),
        )
    assert _code(error) == "profile_disallows_mechanism"


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({}, "parameters_required"),
        ({"secure_aggregation": "parameters"}, "encoding_required"),
        (
            {"secure_aggregation": "parameters", "encoding": {"clipping_norm": 0.5}},
            "encoding_mismatch",
        ),
        (
            {"secure_aggregation": "parameters", "encoding": {"vector_length": 64}},
            "encoding_mismatch",
        ),
        (
            {"secure_aggregation": "parameters", "encoding": {"modulus_bits": 64}},
            "encoding_mismatch",
        ),
        (
            {
                "secure_aggregation": "parameters",
                "encoding": {"parameters_digest": CLIP_DIGEST},
            },
            "encoding_mismatch",
        ),
        (
            {"secure_aggregation": "parameters", "encoding": {"noise_headroom": 1000}},
            "insufficient_noise_headroom",
        ),
        (
            {"secure_aggregation": "other_round", "encoding": {}},
            "parameters_mismatch",
        ),
        (
            {
                "secure_aggregation": "parameters",
                "encoding": {},
                "declaration": {"minimum_noise_contributors": 11},
            },
            "parameters_mismatch",
        ),
    ],
)
def test_distributed_mechanism_needs_matching_round_records(
    kwargs: dict[str, Any], code: str
) -> None:
    parameters = _parameters()
    arguments: dict[str, Any] = {
        "declaration": _distributed(**kwargs.get("declaration", {}))
    }
    if kwargs.get("secure_aggregation") == "parameters":
        arguments["secure_aggregation"] = parameters
    elif kwargs.get("secure_aggregation") == "other_round":
        arguments["secure_aggregation"] = (
            SecureAggregationParameters.from_round_manifest(
                synthetic_round_manifest(
                    round_index=1, previous_manifest_digest=CLIP_DIGEST
                ),
                modulus_bits=32,
            )
        )
    if "encoding" in kwargs:
        arguments["encoding"] = _encoding(parameters, **kwargs["encoding"])
    with pytest.raises(FederatedDpError) as error:
        _central(**arguments)
    assert _code(error) == code


def test_headroom_requirement_covers_the_largest_survivor_set() -> None:
    parameters = _parameters()
    probe = _central(
        declaration=_distributed(),
        encoding=_encoding(parameters),
        secure_aggregation=parameters,
    )
    required = discrete_gaussian_noise_headroom(
        probe.share_variance,  # type: ignore[arg-type]
        shares=parameters.max_participants,
        dimension=LENGTH,
        failure_probability=DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY,
    )
    assert probe.required_noise_headroom == required
    # The tail bound costs about ten standard deviations of the summed noise
    # for this length, and grows with the number of coordinates.
    total_stddev = math.sqrt(float(probe.share_variance) * parameters.max_participants)
    assert 9 * total_stddev < required < 11 * total_stddev
    assert required < discrete_gaussian_noise_headroom(
        probe.share_variance,  # type: ignore[arg-type]
        shares=parameters.max_participants,
        dimension=1 << 20,
        failure_probability=DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY,
    )
    _central(
        declaration=_distributed(),
        encoding=_encoding(parameters, noise_headroom=required),
        secure_aggregation=parameters,
    )
    with pytest.raises(FederatedDpError) as error:
        _central(
            declaration=_distributed(),
            encoding=_encoding(parameters, noise_headroom=required - 1),
            secure_aggregation=parameters,
        )
    assert _code(error) == "insufficient_noise_headroom"


def test_headroom_helper_sizes_a_codec_before_it_exists() -> None:
    parameters = _parameters()
    provisional = _encoding(parameters, noise_headroom=0)
    headroom = distributed_noise_headroom(
        MANIFEST,
        profile=PROFILE,
        declaration=_distributed(),
        encoding=provisional,
        secure_aggregation=parameters,
    )
    mechanism = _central(
        declaration=_distributed(),
        encoding=_encoding(parameters, noise_headroom=headroom),
        secure_aggregation=parameters,
    )
    assert mechanism.required_noise_headroom == headroom
    assert _central().required_noise_headroom is None
    with pytest.raises(FederatedDpError) as error:
        distributed_noise_headroom(
            MANIFEST,
            profile=PROFILE,
            declaration=_declaration(),
            encoding=provisional,
            secure_aggregation=parameters,
        )
    assert _code(error) == "placement_mismatch"
    weak = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(
            minimum_group_size=10,
            clipping_norm=1.0,
            noise_multiplier=0.5,
            target_epsilon=1.0,
            target_delta=1e-6,
        )
    )
    weak_parameters = SecureAggregationParameters.from_round_manifest(
        weak, modulus_bits=32
    )
    with pytest.raises(FederatedDpError) as error:
        distributed_noise_headroom(
            weak,
            profile=PROFILE,
            declaration=_distributed(),
            encoding=_encoding(weak_parameters, noise_headroom=0),
            secure_aggregation=weak_parameters,
        )
    assert _code(error) == "noise_below_target"


# Participant sampling ----------------------------------------------------


def test_central_poisson_amplification_needs_the_sampling_declaration() -> None:
    with pytest.raises(FederatedDpError) as error:
        _central(participant_sampling=None)
    assert _code(error) == "sampling_not_declared"
    mechanism = _central()
    assert mechanism.accounting_charge().sampling_rate == 0.25
    release = mechanism.apply_central(
        _aggregate(),
        contributors=10,
        clipping=_clipping(),
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness(),
    )
    assert release.evidence.participant_sampling_digest == SAMPLING.digest
    assert release.evidence.to_dict()["participant_sampling_digest"] == (
        SAMPLING.digest
    )
    assert release.evidence.eligible is True


@pytest.mark.parametrize(
    "sampling",
    [
        pytest.param(lambda: _poisson_sampling(round_index=1), id="other_round"),
        pytest.param(lambda: _poisson_sampling(0.5), id="other_rate"),
        pytest.param(
            lambda: _poisson_sampling(
                disclosure=ParticipationDisclosure(
                    ledger_discloses_participation=False,
                    status_discloses_participation=True,
                )
            ),
            id="status_disclosed",
        ),
        pytest.param(
            lambda: _poisson_sampling(
                disclosure=ParticipationDisclosure(
                    ledger_discloses_participation=True,
                    status_discloses_participation=False,
                )
            ),
            id="ledger_disclosed",
        ),
        pytest.param(lambda: _poisson_sampling(test_mode=True), id="seeded_test"),
        pytest.param(
            lambda: (
                declare_unsampled_round(
                    round_index=0,
                    procedure=ParticipantSelectionProcedure.FIXED_SIZE,
                    eligible_pseudonyms=_ELIGIBLE,
                    roster_pseudonyms=_ELIGIBLE[:10],
                ).declaration
            ),
            id="fixed_size",
        ),
    ],
)
def test_sampling_declarations_that_do_not_permit_the_rate_are_refused(
    sampling: Any,
) -> None:
    with pytest.raises(FederatedDpError) as error:
        _central(participant_sampling=sampling())
    assert _code(error) == "sampling_mismatch"


def test_full_participation_accepts_only_unamplified_declarations() -> None:
    full = _declaration(
        sampling=FederatedDpSampling.FULL_PARTICIPATION, sampling_rate=1.0
    )
    assert _central(declaration=full).accounting_charge().sampling_rate == 1.0
    chosen = declare_unsampled_round(
        round_index=0,
        procedure=ParticipantSelectionProcedure.OPERATOR_CHOSEN,
        eligible_pseudonyms=_ELIGIBLE,
        roster_pseudonyms=_ELIGIBLE[:12],
    ).declaration
    mechanism = _central(declaration=full, participant_sampling=chosen)
    assert mechanism.accounting_charge().sampling_rate == 1.0
    with pytest.raises(FederatedDpError) as error:
        _central(declaration=full, participant_sampling=SAMPLING)
    assert _code(error) == "sampling_mismatch"
    with pytest.raises(TypeError):
        _central(participant_sampling=SAMPLING.to_dict())


def test_distributed_poisson_is_charged_unamplified_with_or_without_declaration() -> (
    None
):
    parameters = _parameters()
    arguments: dict[str, Any] = {
        "declaration": _distributed(),
        "encoding": _encoding(parameters),
        "secure_aggregation": parameters,
    }
    # Distributed noise never credits amplification, so clients that cannot
    # hold the coordinator's declaration can still build the mechanism.
    plain = _central(**arguments)
    assert plain.accounting_charge().sampling_rate == 1.0
    disclosed = _poisson_sampling(
        disclosure=ParticipationDisclosure(
            ledger_discloses_participation=False, status_discloses_participation=True
        )
    )
    declared = _central(**arguments, participant_sampling=disclosed)
    assert declared.digest == plain.digest
    assert declared._state["participant_sampling_digest"] == disclosed.digest
    with pytest.raises(FederatedDpError) as error:
        _central(**arguments, participant_sampling=_poisson_sampling(0.5))
    assert _code(error) == "sampling_mismatch"


# Central release --------------------------------------------------------


def _aggregate(seed: int = 3) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-10, 10) for _ in range(LENGTH)]


def test_central_release_charges_first_then_adds_calibrated_noise() -> None:
    accountant = RecordingAccountant()
    mechanism = _central()
    values = _aggregate()
    release = mechanism.apply_central(
        values,
        contributors=10,
        clipping=_clipping(),
        accountant=accountant,
        randomness=FederatedDpRandomness.for_testing(11),
    )
    assert accountant.charges == [mechanism.accounting_charge()]
    noise = [noisy - value for noisy, value in zip(release.values, values)]
    assert all(item != 0.0 for item in noise)
    spread = math.sqrt(sum(item * item for item in noise) / LENGTH)
    assert 0.7 * 1.1 < spread < 1.3 * 1.1
    evidence = release.evidence
    assert evidence.placement is FederatedDpPlacement.CENTRAL
    assert evidence.privacy_unit is FederatedDpPrivacyUnit.CLIENT
    assert evidence.noise_stddev == 1.1
    assert evidence.contributor_count == 10
    assert evidence.clipping_evidence_digest == CLIP_DIGEST
    assert evidence.accounting["noise_multiplier"] == 1.1
    assert evidence.accounting["epsilon"] == min(
        order / (2 * 1.1**2) + math.log(1e6) / (order - 1)
        for order in (2, 4, 8, 16, 32, 64)
    )
    assert evidence.accounting["delta"] == 1e-6
    assert evidence.test_randomness is True
    assert evidence.eligible is False
    assert evidence.ineligibility_reasons == ("test_randomness",)


def test_operational_randomness_yields_eligible_evidence() -> None:
    release = _central().apply_central(
        _aggregate(),
        contributors=10,
        clipping=_clipping(),
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness(),
    )
    assert release.evidence.eligible is True
    assert release.evidence.ineligibility_reasons == ()
    assert release.evidence.test_randomness is False


def test_test_randomness_is_reproducible_and_operational_is_not_seedable() -> None:
    def run(randomness: FederatedDpRandomness) -> tuple[float, ...]:
        return (
            _central()
            .apply_central(
                _aggregate(),
                contributors=10,
                clipping=_clipping(),
                accountant=RecordingAccountant(),
                randomness=randomness,
            )
            .values
        )

    assert run(FederatedDpRandomness.for_testing(5)) == run(
        FederatedDpRandomness.for_testing(5)
    )
    with pytest.raises(TypeError):
        FederatedDpRandomness(seed=5)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        FederatedDpRandomness.for_testing("5")  # type: ignore[arg-type]


def test_reused_randomness_and_reused_mechanisms_are_refused() -> None:
    randomness = FederatedDpRandomness()
    mechanism = _central()
    arguments = {
        "contributors": 10,
        "clipping": _clipping(),
        "accountant": RecordingAccountant(),
    }
    mechanism.apply_central(_aggregate(), randomness=randomness, **arguments)
    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(_aggregate(), randomness=randomness, **arguments)
    assert _code(error) == "randomness_reused"
    with pytest.raises(FederatedDpError) as error:
        mechanism.apply_central(
            _aggregate(), randomness=FederatedDpRandomness(), **arguments
        )
    assert _code(error) == "mechanism_used"
    assert randomness.used


@pytest.mark.parametrize(
    ("clipping", "contributors", "code"),
    [
        (None, 10, "clipping_evidence_missing"),
        ("larger", 10, "clipping_mismatch"),
        ("other_count", 10, "clipping_mismatch"),
        ("ok", 9, "insufficient_contributors"),
        ("ok", 51, "insufficient_contributors"),
    ],
)
def test_central_release_refuses_mismatched_clipping_or_quorum(
    clipping: object, contributors: int, code: str
) -> None:
    attestation = {
        None: None,
        "larger": _clipping(norm=1.5),
        "other_count": _clipping(count=11),
        "ok": _clipping(count=contributors),
    }[clipping]  # type: ignore[index]
    accountant = RecordingAccountant()
    randomness = FederatedDpRandomness()
    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(
            _aggregate(),
            contributors=contributors,
            clipping=attestation,
            accountant=accountant,
            randomness=randomness,
        )
    assert _code(error) == code
    assert accountant.charges == []
    assert not randomness.used


def test_smaller_clipping_norm_is_accepted() -> None:
    release = _central().apply_central(
        _aggregate(),
        contributors=10,
        clipping=_clipping(norm=0.5),
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness(),
    )
    assert release.evidence.l2_sensitivity == 1.0


@pytest.mark.parametrize(
    "values",
    [
        [0.0] * (LENGTH - 1),
        [math.nan] + [0.0] * (LENGTH - 1),
        [math.inf] + [0.0] * (LENGTH - 1),
        [True] + [0.0] * (LENGTH - 1),
        ["1"] + [0.0] * (LENGTH - 1),
        "x" * LENGTH,
    ],
)
def test_invalid_aggregates_are_refused(values: object) -> None:
    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(
            values,  # type: ignore[arg-type]
            contributors=10,
            clipping=_clipping(),
            accountant=RecordingAccountant(),
            randomness=FederatedDpRandomness(),
        )
    assert _code(error) == "invalid_update"


def test_refusing_accountant_blocks_the_release() -> None:
    mechanism = _central()
    randomness = FederatedDpRandomness()
    with pytest.raises(FederatedDpError) as error:
        mechanism.apply_central(
            _aggregate(),
            contributors=10,
            clipping=_clipping(),
            accountant=RefusingAccountant(),
            randomness=randomness,
        )
    assert _code(error) == "accounting_failed"
    assert "synthetic budget" not in str(error.value)
    # The attempt consumed both: a refused release cannot be retried silently.
    assert randomness.used
    with pytest.raises(FederatedDpError) as error:
        mechanism.apply_central(
            _aggregate(),
            contributors=10,
            clipping=_clipping(),
            accountant=RecordingAccountant(),
            randomness=FederatedDpRandomness(),
        )
    assert _code(error) == "mechanism_used"


@pytest.mark.parametrize(
    "report", [_Report(math.inf, 1e-6), _Report(-1.0, 1e-6), _Report(1.0, 0.0)]
)
def test_invalid_accountant_results_are_refused(report: _Report) -> None:
    class _Fixed:
        def charge(self, charge: FederatedDpAccountingCharge) -> _Report:
            return report

    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(
            _aggregate(),
            contributors=10,
            clipping=_clipping(),
            accountant=_Fixed(),
            randomness=FederatedDpRandomness(),
        )
    assert _code(error) == "accounting_failed"


def test_randomness_is_required() -> None:
    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(
            _aggregate(),
            contributors=10,
            clipping=_clipping(),
            accountant=RecordingAccountant(),
            randomness=None,  # type: ignore[arg-type]
        )
    assert _code(error) == "randomness_required"
    with pytest.raises(TypeError):
        _central().apply_central(
            _aggregate(),
            contributors=10,
            clipping=_clipping(),
            accountant=RecordingAccountant(),
            randomness=random.Random(1),  # type: ignore[arg-type]
        )


def test_evidence_does_not_depend_on_the_update_values() -> None:
    # A formal guarantee comes from the declaration and accountant, never from
    # what the aggregate looks like or how useful it is.
    first = _central().apply_central(
        _aggregate(1),
        contributors=10,
        clipping=_clipping(),
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness(),
    )
    second = _central().apply_central(
        [0.0] * LENGTH,
        contributors=10,
        clipping=_clipping(),
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness(),
    )
    assert first.evidence.to_dict() == second.evidence.to_dict()
    assert first.evidence.digest == second.evidence.digest
    assert "utility" not in first.evidence.to_json()


def test_evidence_and_reprs_are_value_free() -> None:
    values = _aggregate()
    release = _central().apply_central(
        values,
        contributors=10,
        clipping=_clipping(),
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness.for_testing(424242),
    )
    text = release.evidence.to_json()
    for value in values[:8] + list(release.values[:8]):
        assert repr(value) not in text
    assert "424242" not in text and "seed" not in text
    assert "values" not in repr(release)
    assert repr(FederatedDpRandomness.for_testing(424242)) == (
        "FederatedDpRandomness(test_mode=True)"
    )
    assert json.loads(text)["schema_version"] == (
        "openmed.training.federated.dp_evidence.v1"
    )


def test_randomness_and_mechanisms_cannot_be_copied_or_pickled() -> None:
    randomness = FederatedDpRandomness.for_testing(1)
    for item in (randomness, _central()):
        with pytest.raises(TypeError):
            pickle.dumps(item)
        with pytest.raises(TypeError):
            copy.deepcopy(item)
    with pytest.raises(TypeError):
        copy.copy(randomness)


def test_placement_is_enforced() -> None:
    with pytest.raises(FederatedDpError) as error:
        _central().client_noise_share(
            [0] * LENGTH,
            participant_id="rp-a",
            clipping=_clipping(1),
            randomness=FederatedDpRandomness(),
        )
    assert _code(error) == "placement_mismatch"
    parameters = _parameters()
    distributed = _central(
        declaration=_distributed(),
        encoding=_encoding(parameters),
        secure_aggregation=parameters,
    )
    with pytest.raises(FederatedDpError) as error:
        distributed.apply_central(
            _aggregate(),
            contributors=10,
            clipping=_clipping(),
            accountant=RecordingAccountant(),
            randomness=FederatedDpRandomness(),
        )
    assert _code(error) == "placement_mismatch"


# Distributed release ----------------------------------------------------


def _distributed_mechanism(
    parameters: SecureAggregationParameters,
) -> FederatedDpMechanism:
    return _central(
        declaration=_distributed(),
        encoding=_encoding(parameters),
        secure_aggregation=parameters,
    )


def test_client_share_needs_valid_residues_and_one_update_of_evidence() -> None:
    parameters = _parameters()
    for residues in ([0] * (LENGTH - 1), [-1] + [0] * (LENGTH - 1), [1 << 32] * LENGTH):
        with pytest.raises(FederatedDpError) as error:
            _distributed_mechanism(parameters).client_noise_share(
                residues,
                participant_id="rp-a",
                clipping=_clipping(1),
                randomness=FederatedDpRandomness.for_testing(1),
            )
        assert _code(error) == "invalid_update"
    with pytest.raises(FederatedDpError) as error:
        _distributed_mechanism(parameters).client_noise_share(
            [0] * LENGTH,
            participant_id="rp-a",
            clipping=_clipping(2),
            randomness=FederatedDpRandomness.for_testing(1),
        )
    assert _code(error) == "clipping_mismatch"


def test_injected_discrete_sampler_receives_the_exact_share_variance() -> None:
    parameters = _parameters()
    mechanism = _distributed_mechanism(parameters)
    requested: list[Fraction] = []

    def sampler(sigma_squared: Fraction) -> int:
        requested.append(sigma_squared)
        return 3

    share = mechanism.client_noise_share(
        [5] * LENGTH,
        participant_id="rp-a",
        clipping=_clipping(1),
        randomness=FederatedDpRandomness(discrete_sampler=sampler),
    )
    assert share.values == (8,) * LENGTH
    assert set(requested) == {mechanism.share_variance}
    assert share.receipt == FederatedDpShareReceipt(
        mechanism_digest=mechanism.digest,
        participant_id="rp-a",
        test_randomness=False,
    )
    assert "values" not in repr(share)

    def broken(sigma_squared: Fraction) -> float:
        return 0.5

    with pytest.raises(FederatedDpError) as error:
        _distributed_mechanism(parameters).client_noise_share(
            [5] * LENGTH,
            participant_id="rp-a",
            clipping=_clipping(1),
            randomness=FederatedDpRandomness(discrete_sampler=broken),  # type: ignore[arg-type]
        )
    assert _code(error) == "invalid_noise_draw"

    def failing(sigma_squared: Fraction) -> int:
        raise RuntimeError("synthetic sampler failure 31337")

    with pytest.raises(FederatedDpError) as error:
        _distributed_mechanism(parameters).client_noise_share(
            [5] * LENGTH,
            participant_id="rp-a",
            clipping=_clipping(1),
            randomness=FederatedDpRandomness(discrete_sampler=failing),
        )
    assert _code(error) == "invalid_noise_draw"
    assert "31337" not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__


def test_default_discrete_sampler_is_exact_over_system_randomness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openmed.risk import discrete_sampling

    calls: list[tuple[Fraction, object]] = []
    exact = discrete_sampling.sample_discrete_gaussian

    def spy(sigma_squared: Fraction, *, rng: object = None) -> int:
        calls.append((sigma_squared, rng))
        return exact(sigma_squared, rng=rng)  # type: ignore[arg-type]

    monkeypatch.setattr(discrete_sampling, "sample_discrete_gaussian", spy)
    mechanism = _distributed_mechanism(_parameters())
    share = mechanism.client_noise_share(
        [0] * LENGTH,
        participant_id="rp-a",
        clipping=_clipping(1),
        randomness=FederatedDpRandomness(),
    )
    assert len(calls) == LENGTH
    assert {variance for variance, _ in calls} == {mechanism.share_variance}
    assert len({id(source) for _, source in calls}) == 1
    source = calls[0][1]
    assert type(source) is discrete_sampling.DPRandomSource
    assert source.test_mode is False
    assert share.receipt.test_randomness is False
    calls.clear()
    FederatedDpRandomness.for_testing(3)._discrete_gaussian(Fraction(9, 4))
    assert len(calls) == 1 and calls[0][1].test_mode is True  # type: ignore[attr-defined]


def test_test_randomness_draws_the_exact_discrete_gaussian() -> None:
    from openmed.risk.discrete_sampling import DPRandomSource, sample_discrete_gaussian

    variance = Fraction(1, 4)
    source = FederatedDpRandomness.for_testing(7)
    draws = [source._discrete_gaussian(variance) for _ in range(20_000)]
    reference = DPRandomSource.for_testing(7)
    assert draws[:64] == [
        sample_discrete_gaussian(variance, rng=reference) for _ in range(64)
    ]
    # N_Z(0, 1/4) puts mass 1 / sum_y exp(-2 y**2), about 0.787, on zero. The
    # rounded continuous Gaussian the seeded source used before puts
    # P(|X| < 1/2) = erf(1 / sqrt(2)), about 0.683, there.
    exact_mass = 1 / math.fsum(math.exp(-2 * y * y) for y in range(-20, 21))
    observed = draws.count(0) / len(draws)
    assert abs(observed - exact_mass) < 0.01
    assert abs(observed - math.erf(1 / math.sqrt(2))) > 0.05
    assert all(type(draw) is int for draw in draws)


def _clipping_report(
    bound: float, layers: int = 4, values: tuple[float, float] = (3.0, 4.0)
) -> FederatedClippingReport:
    deltas = {f"adapter.layer_{index}.weight": values for index in range(layers)}
    policy = FederatedClippingPolicy(global_norm_bound=bound)
    return clip_federated_update(deltas, policy=policy).report


def test_clipping_reports_attest_the_whole_update_norm_bound() -> None:
    # Four layers clipped to 0.5 each bound the whole update by exactly 1.0.
    reports = [_clipping_report(0.5) for _ in range(10)]
    attestation = FederatedClippingAttestation.from_clipping_reports(reports)
    assert attestation.clipping_norm == 1.0 == reports[0].update_norm_bound
    assert attestation.clipped_updates == 10
    release = _central().apply_central(
        _aggregate(),
        contributors=10,
        clipping=attestation,
        accountant=RecordingAccountant(),
        randomness=FederatedDpRandomness.for_testing(2),
    )
    assert release.evidence.clipping_evidence_digest == attestation.evidence_digest
    shuffled = FederatedClippingAttestation.from_clipping_reports(reports[::-1])
    assert shuffled == attestation
    # An update already inside its bounds has another report, same bound.
    changed = FederatedClippingAttestation.from_clipping_reports(
        [*reports[:9], _clipping_report(0.5, values=(0.1, 0.1))]
    )
    assert changed.evidence_digest != attestation.evidence_digest
    assert changed.clipping_norm == 1.0


def test_per_layer_bound_is_not_the_dp_sensitivity() -> None:
    # Negative control: two layers at the manifest's C = 1.0 each reach
    # sqrt(2) as a whole, so the mechanism must refuse the attestation.
    reports = [_clipping_report(1.0, layers=2) for _ in range(10)]
    attestation = FederatedClippingAttestation.from_clipping_reports(reports)
    assert Fraction(attestation.clipping_norm) ** 2 >= 2
    assert attestation.clipping_norm == pytest.approx(math.sqrt(2), rel=1e-15)
    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(
            _aggregate(),
            contributors=10,
            clipping=attestation,
            accountant=RecordingAccountant(),
            randomness=FederatedDpRandomness.for_testing(2),
        )
    assert _code(error) == "clipping_mismatch"
    # C / sqrt(2) rounded to the nearest float overshoots by one ulp; rounded
    # down it fits, so the attested bound is exact, not approximate.
    nearest = FederatedClippingAttestation.from_clipping_reports(
        [_clipping_report(math.sqrt(0.5), layers=2)]
    )
    assert nearest.clipping_norm > 1.0
    assert Fraction(nearest.clipping_norm) ** 2 >= 2 * Fraction(math.sqrt(0.5)) ** 2
    down = FederatedClippingAttestation.from_clipping_reports(
        [_clipping_report(math.nextafter(math.sqrt(0.5), 0.0), layers=2)]
    )
    assert down.clipping_norm <= 1.0


def test_clipping_reports_must_share_one_policy() -> None:
    with pytest.raises(FederatedDpError) as error:
        FederatedClippingAttestation.from_clipping_reports(
            [_clipping_report(0.5), _clipping_report(0.25)]
        )
    assert _code(error) == "clipping_mismatch"
    with pytest.raises(FederatedDpError) as error:
        FederatedClippingAttestation.from_clipping_reports([])
    assert _code(error) == "clipping_mismatch"
    with pytest.raises(TypeError):
        FederatedClippingAttestation.from_clipping_reports(
            [_clipping_report(0.5).to_dict()]  # type: ignore[list-item]
        )
    with pytest.raises(TypeError):
        FederatedClippingAttestation.from_clipping_reports(_clipping_report(0.5))  # type: ignore[arg-type]


def _seed(label: str) -> bytes:
    return hashlib.sha256(f"synthetic-dp-seed/{label}".encode()).digest()


@requires_cryptography
@pytest.mark.parametrize("test_mode", [True, False])
def test_distributed_noise_shares_survive_masking_and_are_accounted(
    test_mode: bool,
) -> None:
    parameters = _parameters()
    encoding = _encoding(parameters)
    participants = tuple(f"rp-{index:032x}" for index in range(1, 13))
    rng = random.Random(99)
    updates = {
        name: [rng.uniform(-1.0, 1.0) / math.sqrt(LENGTH) for _ in range(LENGTH)]
        for name in participants
    }
    coordinator = SecureAggregationCoordinator(parameters)
    clients = {
        name: SecureAggregationClient(
            parameters,
            name,
            masking_seed=_seed(f"{name}/masking"),
            self_mask_seed=_seed(f"{name}/self"),
        )
        for name in participants
    }
    for name, client in clients.items():
        coordinator.add_advertisement(client.advertisement, sender=name)
    roster = coordinator.close_roster()
    receipts = []
    for index, name in enumerate(participants):
        randomness = (
            FederatedDpRandomness.for_testing(index)
            if test_mode
            else FederatedDpRandomness()
        )
        share = _distributed_mechanism(parameters).client_noise_share(
            encoding.encode(updates[name]),
            participant_id=name,
            clipping=_clipping(1),
            randomness=randomness,
        )
        receipts.append(share.receipt)
        coordinator.add_masked_update(
            clients[name].mask(share.values, roster), sender=name
        )
    request = coordinator.unmask_request()
    accountant = RecordingAccountant()
    coordinator_mechanism = _distributed_mechanism(parameters)
    evidence = coordinator_mechanism.authorize_distributed_release(
        request,
        receipts=receipts,
        clipping=_clipping(len(participants)),
        accountant=accountant,
    )
    assert accountant.charges == [coordinator_mechanism.accounting_charge()]
    assert evidence.placement is FederatedDpPlacement.DISTRIBUTED
    assert evidence.contributor_count == 12
    assert evidence.encoding_digest == encoding.digest
    assert evidence.accounting["sampling_rate"] == 1.0
    assert evidence.eligible is (not test_mode)
    for name in participants:
        coordinator.add_reveal(clients[name].reveal(request), sender=name)
    decoded = encoding.decode(coordinator.finalize().values)
    total_stddev = math.sqrt(12 * float(coordinator_mechanism.share_variance)) / (
        1 << 16
    )
    for index, value in enumerate(decoded):
        exact = math.fsum(updates[name][index] for name in participants)
        assert abs(value - exact) < 8 * total_stddev
    assert any(
        abs(value - math.fsum(updates[name][index] for name in participants)) > 1e-3
        for index, value in enumerate(decoded)
    )


def test_distributed_release_needs_receipts_from_exactly_the_survivors() -> None:
    parameters = _parameters()
    mechanism = _distributed_mechanism(parameters)
    survivors = tuple(f"rp-{index:032x}" for index in range(1, 11))
    request = UnmaskRequest(
        parameters_digest=parameters.digest,
        roster_digest=CLIP_DIGEST,
        survivors=survivors,
        dropped=(),
    )
    receipts = [
        FederatedDpShareReceipt(
            mechanism_digest=mechanism.digest,
            participant_id=name,
            test_randomness=False,
        )
        for name in survivors
    ]
    for bad in (
        receipts[:-1],
        receipts + receipts[:1],
        receipts[:-1]
        + [
            FederatedDpShareReceipt(
                mechanism_digest=CLIP_DIGEST,
                participant_id=survivors[-1],
                test_randomness=False,
            )
        ],
    ):
        with pytest.raises(FederatedDpError) as error:
            _distributed_mechanism(parameters).authorize_distributed_release(
                request,
                receipts=bad,
                clipping=_clipping(10),
                accountant=RecordingAccountant(),
            )
        assert _code(error) == "receipt_mismatch"
    few = UnmaskRequest(
        parameters_digest=parameters.digest,
        roster_digest=CLIP_DIGEST,
        survivors=survivors[:9],
        dropped=survivors[9:],
    )
    with pytest.raises(FederatedDpError) as error:
        mechanism.authorize_distributed_release(
            few,
            receipts=receipts[:9],
            clipping=_clipping(9),
            accountant=RecordingAccountant(),
        )
    assert _code(error) == "insufficient_contributors"
    other = UnmaskRequest(
        parameters_digest=CLIP_DIGEST,
        roster_digest=CLIP_DIGEST,
        survivors=survivors,
        dropped=(),
    )
    with pytest.raises(FederatedDpError) as error:
        mechanism.authorize_distributed_release(
            other,
            receipts=receipts,
            clipping=_clipping(10),
            accountant=RecordingAccountant(),
        )
    assert _code(error) == "parameters_mismatch"
    with pytest.raises(FederatedDpError) as error:
        mechanism.authorize_distributed_release(
            request,
            receipts=receipts,
            clipping=None,
            accountant=RecordingAccountant(),
        )
    assert _code(error) == "clipping_evidence_missing"
    evidence = mechanism.authorize_distributed_release(
        request,
        receipts=list(reversed(receipts)),
        clipping=_clipping(10),
        accountant=RecordingAccountant(),
    )
    assert evidence.eligible


def test_one_test_share_makes_distributed_evidence_ineligible() -> None:
    parameters = _parameters()
    mechanism = _distributed_mechanism(parameters)
    survivors = tuple(f"rp-{index:032x}" for index in range(1, 11))
    receipts = [
        FederatedDpShareReceipt(
            mechanism_digest=mechanism.digest,
            participant_id=name,
            test_randomness=index == 3,
        )
        for index, name in enumerate(survivors)
    ]
    evidence = mechanism.authorize_distributed_release(
        UnmaskRequest(
            parameters_digest=parameters.digest,
            roster_digest=CLIP_DIGEST,
            survivors=survivors,
            dropped=(),
        ),
        receipts=receipts,
        clipping=_clipping(10),
        accountant=RecordingAccountant(),
    )
    assert not evidence.eligible
    assert evidence.ineligibility_reasons == ("test_randomness",)


# Errors -----------------------------------------------------------------


def test_errors_are_rooted_value_free_and_picklable() -> None:
    captured = []
    for marker in _MARKERS:
        with pytest.raises(FederatedDpError) as error:
            _declaration(adjacency=marker)
        captured.append(error.value)
    with pytest.raises(FederatedDpError) as error:
        _central().apply_central(
            [123456.789] * (LENGTH - 1),
            contributors=10,
            clipping=_clipping(),
            accountant=RecordingAccountant(),
            randomness=FederatedDpRandomness(),
        )
    captured.append(error.value)
    for item in captured:
        assert isinstance(item, ValueError)
        assert isinstance(item, OpenMedError)
        text = str(item)
        assert all(marker not in text for marker in _MARKERS)
        assert "123456" not in text
        clone = pickle.loads(pickle.dumps(item))
        assert (clone.code, str(clone)) == (item.code, text)


def test_charge_fields_match_the_renyi_round_record() -> None:
    charge = _central().accounting_charge()
    assert set(charge.renyi_round()) == {
        "round_index",
        "sampling_rate",
        "clipping_norm",
        "noise_multiplier",
    }
    assert json.dumps(charge.to_dict(), sort_keys=True)


# Summed discrete Gaussian bound ------------------------------------------
#
# Kairouz, Liu and Steinke (ICML 2021), arXiv:2102.06387v4, Proposition 14
# eq. (17), written out independently of the module.


def _paper_tau(shares: int, variance: float) -> float:
    return 10 * sum(
        math.exp(-2 * math.pi**2 * variance * k / (k + 1)) for k in range(1, shares)
    )


def _paper_terms(
    shares: int, variance: float, dimension: int, l1: int, l2: int
) -> tuple[float, float, float]:
    tau = _paper_tau(shares, variance)
    ratio_squared = l2**2 / (shares * variance)
    l1_ratio = l1 / (math.sqrt(shares) * math.sqrt(variance))
    return (
        math.sqrt(ratio_squared + 2 * tau * dimension),
        math.sqrt(ratio_squared + 2 * l1_ratio * tau + tau**2 * dimension),
        math.sqrt(ratio_squared) + tau * math.sqrt(dimension),
    )


def _bound(shares: int, variance: Fraction, dimension: int, l1: int, l2: int) -> float:
    return _distributed_epsilon(
        l2_sensitivity=l2,
        l1_sensitivity=l1,
        sigma_squared=variance,
        shares=shares,
        dimension=dimension,
    )


def test_distributed_bound_hand_computed_regression_case() -> None:
    # n = 10, s = 2, d = 4, D1 = 4, D2 = 2. tau is about 7.2e-17, so all
    # three terms equal sqrt(D2**2 / (n s**2)) = sqrt(0.1) to double precision.
    tau = 10 * sum(math.exp(-8 * math.pi**2 * k / (k + 1)) for k in range(1, 10))
    assert 7.1e-17 < tau < 7.3e-17
    epsilon = _bound(10, Fraction(4), 4, 4, 2)
    assert epsilon >= math.sqrt(0.1)
    assert epsilon == pytest.approx(math.sqrt(0.1), rel=1e-15)
    # The same case with s = 1/2: tau is about 2.345 and the first term wins.
    small = _bound(10, Fraction(1, 4), 4, 4, 2)
    tau = _paper_tau(10, 0.25)
    assert 2.34 < tau < 2.35
    hand = math.sqrt(2**2 / (10 * 0.25) + 2 * tau * 4)
    assert small >= hand
    assert small == pytest.approx(4.5124940502979234, rel=1e-13)


@pytest.mark.parametrize(
    ("shares", "variance", "dimension", "l1", "l2", "smallest"),
    [
        (10, Fraction(4), 4, 4, 2, None),
        (10, Fraction(1, 4), 4, 4, 2, 0),
        (100, Fraction(1, 4), 1000, 1, 1, 0),
        (50, Fraction(1, 4), 64, 8, 4, 0),
        (3, Fraction(1, 4), 16, 2, 2, 1),
        (2, Fraction(1, 2), 9, 3, 3, None),
        (1, Fraction(1, 4), 8, 4, 2, None),
    ],
)
def test_distributed_bound_is_the_minimum_of_the_three_terms(
    shares: int,
    variance: Fraction,
    dimension: int,
    l1: int,
    l2: int,
    smallest: int | None,
) -> None:
    terms = _paper_terms(shares, float(variance), dimension, l1, l2)
    epsilon = _bound(shares, variance, dimension, l1, l2)
    exact = min(terms)
    # Never below the true minimum, and equal to it up to upward rounding.
    assert epsilon >= exact
    assert epsilon == pytest.approx(exact, rel=1e-13)
    if smallest is not None:
        assert terms[smallest] == exact
        assert all(
            terms[smallest] < term for i, term in enumerate(terms) if i != smallest
        )


def test_negative_control_the_old_first_term_under_reports_epsilon() -> None:
    # The term sqrt(D2**2 / (n s**2) + tau * D1 / 2) is not in Proposition 14.
    # For small shares and a wide vector it is far below every paper term, so
    # a bound using it would claim much more privacy than the paper proves.
    shares, variance, dimension, l1, l2 = 100, 0.25, 1000, 1, 1
    tau = _paper_tau(shares, variance)
    old = min(
        math.sqrt(l2**2 / (shares * variance) + tau * l1 / 2),
        math.sqrt(l2**2 / (shares * variance)) + tau * math.sqrt(dimension),
    )
    epsilon = _bound(shares, Fraction(1, 4), dimension, l1, l2)
    assert old < 2.3
    assert epsilon > 139
    assert old < epsilon
    assert old < min(_paper_terms(shares, variance, dimension, l1, l2))


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"sigma_squared": Fraction(1, 5)}, "share_parameter_too_small"),
        ({"sigma_squared": 4.0}, "share_parameter_too_small"),
        ({"l2_sensitivity": 2.0}, "non_integer_sensitivity"),
        ({"l2_sensitivity": True}, "non_integer_sensitivity"),
        ({"l1_sensitivity": 0}, "non_integer_sensitivity"),
        ({"shares": 0}, "non_integer_sensitivity"),
        ({"dimension": 1.5}, "non_integer_sensitivity"),
    ],
)
def test_distributed_bound_refuses_unsupported_inputs(
    kwargs: dict[str, object], code: str
) -> None:
    arguments: dict[str, object] = {
        "l2_sensitivity": 2,
        "l1_sensitivity": 4,
        "sigma_squared": Fraction(4),
        "shares": 10,
        "dimension": 4,
    }
    arguments.update(kwargs)
    with pytest.raises(FederatedDpError) as error:
        _distributed_epsilon(**arguments)  # type: ignore[arg-type]
    assert _code(error) == code


def test_distributed_noise_supports_add_or_remove_adjacency_only() -> None:
    with pytest.raises(FederatedDpError) as error:
        _distributed(adjacency=FederatedDpAdjacency.REPLACE_ONE)
    assert _code(error) == "unsupported_adjacency"
    assert _declaration(adjacency=FederatedDpAdjacency.REPLACE_ONE)
