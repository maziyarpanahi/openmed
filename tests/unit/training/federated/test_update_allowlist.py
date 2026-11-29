"""Offline tests for screening received updates against a round allowlist."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass

import pytest

from openmed.training.federated.update_allowlist import (
    FEDERATED_DTYPE_ITEMSIZES,
    MAX_FEDERATED_UPDATE_ENTRIES,
    FederatedDenseTensor,
    FederatedQuarantineReason,
    FederatedTensor,
    FederatedUpdateAllowlist,
    FederatedUpdateDecision,
)
from openmed.training.federated_update_metadata import FederatedParameterMetadata
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

R = FederatedQuarantineReason
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


@pytest.fixture
def allowlist() -> FederatedUpdateAllowlist:
    return FederatedUpdateAllowlist.from_manifest(synthetic_round_manifest())


def _tensor(shape: tuple[int, ...], value: float = 0.5, dtype: str = "float32"):
    return FederatedDenseTensor(shape, dtype, (value,) * math.prod(shape))


def _valid_update() -> dict[str, object]:
    return {
        "adapter.lora_A.weight": _tensor((4, 16)),
        "adapter.lora_B.weight": _tensor((16, 4), -0.25),
    }


def _screen(allowlist: FederatedUpdateAllowlist, update: object):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        return allowlist.screen(update)  # type: ignore[arg-type]


@dataclass
class _ForgedTensor:
    """A tensor view whose reported metadata a test can choose freely."""

    shape: object = (4, 16)
    dtype: object = "float32"
    nbytes: object = 256
    finite: object = True

    def all_finite(self) -> object:
        return self.finite


class _ExplodingTensor:
    @property
    def shape(self) -> tuple[int, ...]:
        raise RuntimeError("placeholder-site-id")

    dtype = "float32"
    nbytes = 256

    def all_finite(self) -> bool:
        return True


def test_allowlist_comes_from_the_verified_manifest(allowlist) -> None:
    manifest = synthetic_round_manifest()
    assert allowlist.manifest_digest == manifest.digest
    assert allowlist.parameters == manifest.update_policy.parameters
    with pytest.raises(TypeError):
        FederatedUpdateAllowlist.from_manifest(manifest.to_dict())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FederatedUpdateAllowlist("sha256:00", allowlist.parameters)
    with pytest.raises(ValueError):
        FederatedUpdateAllowlist(manifest.digest, ())


def test_exact_update_is_accepted_with_a_value_free_record(allowlist) -> None:
    screening = _screen(allowlist, _valid_update())

    assert screening.accepted
    assert screening.decision is FederatedUpdateDecision.ACCEPTED
    assert screening.reasons == ()
    assert screening.accepted_parameter_count == 2
    assert screening.unexpected_entry_count == 0
    assert screening.to_json() == (
        json.dumps(screening.to_dict(), indent=2, sort_keys=True) + "\n"
    )
    assert "0.5" not in screening.to_json()


@pytest.mark.parametrize(
    "extra,reason",
    [
        ("base_model.encoder.layer.0.attention.query.weight", R.UNEXPECTED_PARAMETER),
        ("optimizer.state.exp_avg", R.UNEXPECTED_PARAMETER),
        ("adapter.lora_C.weight", R.UNEXPECTED_PARAMETER),
    ],
)
def test_unexpected_tensors_quarantine_the_update(allowlist, extra, reason) -> None:
    update = _valid_update()
    update[extra] = _tensor((2, 2))

    screening = _screen(allowlist, update)

    assert screening.decision is FederatedUpdateDecision.QUARANTINED
    assert screening.reasons == (reason,)
    assert screening.unexpected_entry_count == 1
    assert screening.accepted_parameter_count == 2
    assert extra not in screening.to_json()


@pytest.mark.parametrize("case", FORBIDDEN_FIELD_CASES, ids=lambda case: case.field)
def test_non_tensor_attachments_are_quarantined_without_echo(allowlist, case) -> None:
    update = _valid_update()
    update[case.field] = case.value

    screening = _screen(allowlist, update)

    assert screening.reasons == (R.NON_TENSOR_ATTACHMENT,)
    rendered = screening.to_json()
    assert case.field not in rendered
    if case.marker:
        assert case.marker not in rendered


@pytest.mark.parametrize("marker", _MARKERS)
def test_covert_entry_names_are_never_echoed(allowlist, marker) -> None:
    update = _valid_update()
    update[marker] = _tensor((1,))
    update[("tuple", marker)] = _tensor((1,))

    screening = _screen(allowlist, update)

    assert set(screening.reasons) == {R.UNEXPECTED_PARAMETER, R.INVALID_ENTRY_NAME}
    assert screening.unexpected_entry_count == 2
    assert marker not in screening.to_json()


@pytest.mark.parametrize(
    "tensor,reason",
    [
        (_ForgedTensor(shape=(16, 4)), R.SHAPE_MISMATCH),
        (_ForgedTensor(shape=(4, 16, 1)), R.SHAPE_MISMATCH),
        (_ForgedTensor(shape=[4, 16]), R.SHAPE_MISMATCH),
        (_ForgedTensor(shape=(4.0, 16)), R.SHAPE_MISMATCH),
        (_ForgedTensor(dtype="float16", nbytes=128), R.DTYPE_MISMATCH),
        (_ForgedTensor(dtype="int8"), R.DTYPE_MISMATCH),
        (_ForgedTensor(nbytes=257), R.BYTE_SIZE_MISMATCH),
        (_ForgedTensor(nbytes=256.0), R.BYTE_SIZE_MISMATCH),
        (_ForgedTensor(finite=False), R.NON_FINITE_VALUES),
        (_ForgedTensor(finite="yes"), R.NON_FINITE_VALUES),
        (_tensor((4, 16), math.nan), R.NON_FINITE_VALUES),
        (_tensor((4, 16), math.inf), R.NON_FINITE_VALUES),
        (_ExplodingTensor(), R.UNREADABLE_TENSOR),
        (b"\x00" * 256, R.NON_TENSOR_ATTACHMENT),
        ({"shape": [4, 16]}, R.NON_TENSOR_ATTACHMENT),
    ],
)
def test_allowlisted_parameters_must_match_exactly(allowlist, tensor, reason) -> None:
    update = _valid_update()
    update["adapter.lora_A.weight"] = tensor

    screening = _screen(allowlist, update)

    assert screening.decision is FederatedUpdateDecision.QUARANTINED
    assert screening.reasons == (reason,)
    assert screening.parameter_findings == (("adapter.lora_A.weight", reason),)
    assert screening.accepted_parameter_count == 1
    assert "placeholder-site-id" not in screening.to_json()


def test_missing_parameters_and_multiple_reasons_are_all_reported(allowlist) -> None:
    update = {"adapter.lora_B.weight": _tensor((16, 4), math.nan), "notes": "free text"}

    screening = _screen(allowlist, update)

    assert screening.reasons == (
        R.MISSING_PARAMETER,
        R.NON_FINITE_VALUES,
        R.NON_TENSOR_ATTACHMENT,
    )
    assert screening.parameter_findings == (
        ("adapter.lora_A.weight", R.MISSING_PARAMETER),
        ("adapter.lora_B.weight", R.NON_FINITE_VALUES),
    )
    assert _screen(allowlist, {}).reasons == (R.MISSING_PARAMETER,)


def test_non_mapping_and_oversized_updates_are_quarantined(allowlist) -> None:
    assert _screen(allowlist, [("adapter.lora_A.weight", 1)]).reasons == (
        R.NON_TENSOR_ATTACHMENT,
    )
    flood = {f"entry_{index}": 0 for index in range(MAX_FEDERATED_UPDATE_ENTRIES + 1)}
    screening = _screen(allowlist, flood)
    assert screening.reasons == (R.ENTRY_LIMIT_EXCEEDED,)
    assert screening.parameter_findings == ()


def test_dense_tensor_reference_implementation() -> None:
    tensor = _tensor((2, 3), dtype="bfloat16")
    assert isinstance(tensor, FederatedTensor)
    assert tensor.nbytes == 6 * FEDERATED_DTYPE_ITEMSIZES["bfloat16"]
    assert tensor.all_finite()
    for shape, dtype, values in (
        ((2, 0), "float32", ()),
        ((2,), "int8", (1, 2)),
        ((2,), "float32", (1.0,)),
        ((2,), "float32", (1.0, True)),
        ((2,), "float32", [1.0, 2.0]),
    ):
        with pytest.raises(ValueError):
            FederatedDenseTensor(shape, dtype, values)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FEDERATED_DTYPE_ITEMSIZES["int8"] = 1  # type: ignore[index]


def test_allowlist_parameters_match_the_released_metadata_contract(allowlist) -> None:
    assert all(
        type(item) is FederatedParameterMetadata for item in allowlist.parameters
    )
    assert set(FEDERATED_DTYPE_ITEMSIZES) == {
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }


def test_screening_warns_once_per_process(allowlist) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        allowlist.screen(_valid_update())
        allowlist.screen(_valid_update())
    assert [item.category for item in caught] == [OpenMedExperimentalWarning]
    assert caught[0].filename == __file__
