"""Offline tests for the federated client capability envelope."""

from __future__ import annotations

import copy
import json
import warnings
from typing import Any

import pytest

from openmed.training.federated.capabilities import (
    FEDERATED_CAPABILITY_ERROR_CODES,
    FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION,
    FederatedAdapterFormat,
    FederatedCapabilityError,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
    example_count_band,
    require_profile_support,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    REQUIRED_FEDERATED_MECHANISMS,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

GOLDEN_DIGEST = (
    "sha256:626194a055edf7ae36fe242679567268ee0dc75e0b56ed3dbe5b2e858de5549f"
)
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _limits(**changes: Any) -> FederatedPrivacyLimits:
    values: dict[str, Any] = {
        "minimum_group_size": 10,
        "requires_clipping": True,
        "requires_dp_noise": True,
        "max_epsilon": 8,
        "max_delta": 1e-6,
    }
    values.update(changes)
    return FederatedPrivacyLimits(**values)


def _capabilities(**changes: Any) -> FederatedClientCapabilities:
    values: dict[str, Any] = {
        "protocol_versions": ("v1",),
        "mechanisms": tuple(FederatedMechanism),
        "training_backends": (FederatedTrainingBackend.TORCH,),
        "adapter_formats": (FederatedAdapterFormat.DENSE,),
        "resource_class": FederatedResourceClass.MEDIUM,
        "deterministic_kernels": True,
        "example_count_band": example_count_band(2500),
        "privacy_limits": _limits(),
    }
    values.update(changes)
    return FederatedClientCapabilities(**values)


def _payload() -> dict[str, Any]:
    return _capabilities().to_dict()


def _parse(payload: object) -> FederatedClientCapabilities:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        if isinstance(payload, str):
            return FederatedClientCapabilities.from_json(payload)
        return FederatedClientCapabilities.from_dict(payload)


def _rejection(payload: object) -> FederatedCapabilityError:
    with pytest.raises(FederatedCapabilityError) as error:
        _parse(payload)
    assert error.value.code in FEDERATED_CAPABILITY_ERROR_CODES
    assert error.value.__cause__ is None
    return error.value


def test_envelope_round_trips_with_a_pinned_digest_and_canonical_order() -> None:
    capabilities = _capabilities(
        training_backends=(FederatedTrainingBackend.TORCH, FederatedTrainingBackend.MLX)
    )
    payload = capabilities.to_dict()

    assert payload["schema_version"] == FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION
    assert payload["training_backends"] == ["mlx", "torch"]
    assert payload["privacy_limits"]["max_epsilon"] == 8.0
    assert _parse(capabilities.to_json()) == capabilities
    assert _parse(json.loads(capabilities.to_json())).to_json() == (
        capabilities.to_json()
    )
    assert _capabilities().digest == GOLDEN_DIGEST
    reordered = _payload()
    reordered["mechanisms"] = list(reversed(reordered["mechanisms"]))
    assert _parse(reordered).digest == GOLDEN_DIGEST


@pytest.mark.parametrize(
    "count,band",
    [
        (0, FederatedExampleCountBand.BELOW_100),
        (99, FederatedExampleCountBand.BELOW_100),
        (100, FederatedExampleCountBand.FROM_100_TO_999),
        (999, FederatedExampleCountBand.FROM_100_TO_999),
        (1000, FederatedExampleCountBand.FROM_1000_TO_9999),
        (99_999, FederatedExampleCountBand.FROM_10000_TO_99999),
        (100_000, FederatedExampleCountBand.AT_LEAST_100000),
        (10**12, FederatedExampleCountBand.AT_LEAST_100000),
    ],
)
def test_example_counts_are_banded_on_the_site(
    count: int, band: FederatedExampleCountBand
) -> None:
    assert example_count_band(count) is band


@pytest.mark.parametrize("count", [-1, 2.5, True, "100"])
def test_invalid_example_counts_are_rejected(count: object) -> None:
    with pytest.raises(FederatedCapabilityError) as error:
        example_count_band(count)  # type: ignore[arg-type]
    assert error.value.code == "invalid_example_count"


@pytest.mark.parametrize("case", FORBIDDEN_FIELD_CASES, ids=lambda case: case.field)
def test_over_disclosing_reports_are_rejected_without_echoing_values(case) -> None:
    for target in ("top", "limits"):
        payload = copy.deepcopy(_payload())
        container = payload if target == "top" else payload["privacy_limits"]
        container[case.field] = case.value

        for candidate in (payload, json.dumps(payload)):
            error = _rejection(candidate)
            assert error.code == "invalid_fields"
            if case.marker:
                assert case.marker not in str(error)


@pytest.mark.parametrize(
    "field",
    ["exact_example_count", "local_accuracy", "hardware_serial", "gpu_model"],
)
def test_undeclared_detail_fields_cannot_enter_the_envelope(field: str) -> None:
    payload = _payload()
    payload[field] = 1234
    assert _rejection(payload).code == "invalid_fields"


@pytest.mark.parametrize("marker", _MARKERS)
def test_unknown_values_are_rejected_without_echoing_them(marker: str) -> None:
    for field in ("training_backends", "mechanisms", "adapter_formats"):
        payload = _payload()
        payload[field] = [*payload[field], marker]
        assert marker not in str(_rejection(payload))
    for field in ("resource_class", "example_count_band"):
        payload = _payload()
        payload[field] = marker
        assert marker not in str(_rejection(payload))
    payload = _payload()
    payload["protocol_versions"] = [marker]
    assert _rejection(payload).code == "invalid_protocol_versions"


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("schema_version", "openmed.training.federated.client_capabilities.v0", None),
        ("protocol_versions", [], "invalid_protocol_versions"),
        ("protocol_versions", ["v1", "v1"], "invalid_protocol_versions"),
        ("protocol_versions", ["1"], "invalid_protocol_versions"),
        ("mechanisms", ["sha256_digest"], "missing_required_mechanism"),
        ("mechanisms", ["sha256_digest", "sha256_digest"], "invalid_mechanisms"),
        ("training_backends", [], "invalid_training_backends"),
        ("adapter_formats", ["lora"], "invalid_adapter_formats"),
        ("resource_class", "huge", "invalid_resource_class"),
        ("deterministic_kernels", "yes", "invalid_deterministic_kernels"),
        ("example_count_band", 2500, "invalid_example_count"),
    ],
)
def test_malformed_fields_fail_with_stable_codes(
    field: str, value: object, code: str | None
) -> None:
    payload = _payload()
    payload[field] = value
    assert _rejection(payload).code == (code or "unsupported_schema")


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"minimum_group_size": 4}, "invalid_privacy_limits"),
        ({"minimum_group_size": 10_001}, "invalid_privacy_limits"),
        ({"minimum_group_size": True}, "invalid_privacy_limits"),
        ({"requires_clipping": 1}, "invalid_privacy_limits"),
        ({"requires_clipping": False}, "inconsistent_privacy_limits"),
        ({"max_epsilon": None}, "invalid_privacy_limits"),
        ({"max_epsilon": 0}, "invalid_privacy_limits"),
        ({"max_epsilon": 101}, "invalid_privacy_limits"),
        ({"max_epsilon": float("nan")}, "invalid_privacy_limits"),
        ({"max_delta": 0.01}, "invalid_privacy_limits"),
        ({"max_delta": True}, "invalid_privacy_limits"),
        (
            {"requires_dp_noise": False, "max_epsilon": 8, "max_delta": None},
            "inconsistent_privacy_limits",
        ),
    ],
)
def test_privacy_limits_fail_closed(changes: dict[str, Any], code: str) -> None:
    with pytest.raises(FederatedCapabilityError) as error:
        _limits(**changes)
    assert error.value.code == code


def test_limits_without_noise_have_no_budget() -> None:
    limits = _limits(requires_dp_noise=False, max_epsilon=None, max_delta=None)
    assert limits.to_dict()["max_epsilon"] is None


def test_privacy_limits_must_match_supported_mechanisms() -> None:
    required_only = tuple(REQUIRED_FEDERATED_MECHANISMS)
    with pytest.raises(FederatedCapabilityError) as error:
        _capabilities(mechanisms=required_only)
    assert error.value.code == "inconsistent_privacy_limits"

    no_noise = _limits(requires_dp_noise=False, max_epsilon=None, max_delta=None)
    with pytest.raises(FederatedCapabilityError) as error:
        _capabilities(mechanisms=required_only, privacy_limits=no_noise)
    assert error.value.code == "inconsistent_privacy_limits"

    relaxed = _limits(
        requires_clipping=False,
        requires_dp_noise=False,
        max_epsilon=None,
        max_delta=None,
    )
    assert _capabilities(mechanisms=required_only, privacy_limits=relaxed)


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        "{",
        '{"schema_version": "a", "schema_version": "b"}',
        json.dumps(_capabilities().to_dict()).replace("8.0", "NaN"),
        json.dumps(_capabilities().to_dict()).replace("8.0", "1e400"),
        " " * (16 * 1024 + 1),
    ],
)
def test_strict_json_fails_closed(payload: str) -> None:
    assert _rejection(payload).code in {
        "invalid_fields",
        "invalid_json",
        "invalid_privacy_limits",
    }


def test_constructor_requires_typed_members() -> None:
    with pytest.raises(FederatedCapabilityError) as error:
        _capabilities(training_backends=("torch",))
    assert error.value.code == "invalid_training_backends"
    with pytest.raises(AttributeError):
        _capabilities().resource_class = FederatedResourceClass.XLARGE  # type: ignore[misc]


def test_profile_support_checks_version_and_required_privacy() -> None:
    capabilities = _capabilities()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        require_profile_support(capabilities, DEFAULT_FEDERATED_PROTOCOL_PROFILE)
    assert [item.category for item in caught] == [OpenMedExperimentalWarning]

    narrow = FederatedProtocolProfile(
        protocol_version="v1",
        mechanisms=tuple(REQUIRED_FEDERATED_MECHANISMS),
        round_phases=DEFAULT_FEDERATED_PROTOCOL_PROFILE.round_phases,
        trust_assumptions=DEFAULT_FEDERATED_PROTOCOL_PROFILE.trust_assumptions,
        threats=DEFAULT_FEDERATED_PROTOCOL_PROFILE.threats,
    )
    with pytest.raises(FederatedCapabilityError) as error:
        require_profile_support(capabilities, narrow)
    assert error.value.code == "privacy_limits_not_allowed"

    future_only = _capabilities(protocol_versions=("v2",))
    with pytest.raises(FederatedCapabilityError) as error:
        require_profile_support(future_only, DEFAULT_FEDERATED_PROTOCOL_PROFILE)
    assert error.value.code == "unsupported_protocol_version"

    with pytest.raises(TypeError):
        require_profile_support(capabilities.to_dict(), narrow)  # type: ignore[arg-type]


def test_capability_error_is_rooted_and_keeps_its_code() -> None:
    import pickle

    from openmed.core.errors import OpenMedError

    error = FederatedCapabilityError("invalid_fields", "invalid capability fields")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "invalid_fields"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored)) == (error.code, str(error))
