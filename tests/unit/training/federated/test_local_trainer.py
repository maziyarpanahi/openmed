"""Offline tests for the local-only federated adapter trainer.

The training backend is a pure-Python fake, so no numerical framework is
needed. Every example, digest and seed is synthetic.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import socket
import struct
import subprocess
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.adapters.recipe import (
    AdapterTrainingRecipeError,
    LocalTrainingAsset,
    ParameterEfficientAdapterConfig,
)
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedCapabilityError,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.local_trainer import (
    FEDERATED_ADAPTER_DTYPE_ITEMSIZES,
    FEDERATED_LOCAL_TRAINER_ERROR_CODES,
    FEDERATED_LOCAL_UPDATE_SCHEMA_VERSION,
    FederatedAdapterTensor,
    FederatedLocalAdapterTrainer,
    FederatedLocalTrainingConfig,
    FederatedLocalTrainingError,
    FederatedLocalTrainingPlan,
    FederatedUpdateTransformContext,
    adapter_update_digest,
    decode_adapter_delta,
    decode_adapter_update,
    encode_adapter_delta,
    encode_adapter_update,
)
from openmed.training.federated.mechanism_compatibility import FederatedDpPlacement
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
)
from openmed.training.federated.round_manifest import (
    FederatedOptimizer,
    FederatedOptimizerSettings,
    FederatedRoundManifest,
    FederatedRoundManifestError,
    FederatedRoundPrivacy,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schema_fingerprint import fingerprint_update_schema
from openmed.training.federated_update_encoding import (
    FEDERATED_UPDATE_ENCODING_VERSION,
    FederatedUpdateEncodingError,
    admit_federated_update,
    digest_federated_update,
)
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
)
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import (
    SYNTHETIC_MODEL_DIGEST,
    SYNTHETIC_ROUND_START,
    synthetic_round_manifest,
    synthetic_update_policy,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

EXAMPLE_MARKER = "placeholder example text"
SEED = 987_654_321_987
INSIDE_WINDOW = SYNTHETIC_ROUND_START + timedelta(minutes=90)
COLLECTING = FederatedRoundLifecycle(state=FederatedRoundState.COLLECTING)
GOLDEN_DELTA_DIGEST = (
    "sha256:0f7f1aa7a3cc788cf55e6e0f6ba9de721181e390fb08ee31403b4d2b233661e7"
)
"""Plain SHA-256 of the small delta's local safetensors file."""
GOLDEN_UPDATE_DIGEST = (
    "sha256:db99c30f00f124fe918606263e39e727c0d1ab9876fd9df20b65dee4c74055ed"
)
"""Canonical ``update_digest`` of the small delta's OMFU encoding."""
_CLIP = FederatedMechanism.L2_UPDATE_CLIPPING
_NOISE = FederatedMechanism.GAUSSIAN_DP_NOISE


# --- Synthetic backend and transforms ---------------------------------------


def _example_value(example: object) -> float:
    digest = hashlib.sha256(str(example).encode("utf-8")).digest()
    return int.from_bytes(digest[:2], "big") / 65536


class FakeSession:
    """Order-sensitive toy trainer: the delta depends on every batch."""

    def __init__(self, backend: FakeBackend, plan: FederatedLocalTrainingPlan):
        self.backend = backend
        self.plan = plan
        self.state = {item.name: [0.0] * item.element_count for item in plan.parameters}
        self.steps = 0
        self.closed = False
        if backend.fail_on == "open":
            raise RuntimeError(EXAMPLE_MARKER)
        if backend.egress_on == "open":
            socket.create_connection(("192.0.2.1", 9), timeout=0.01)

    @property
    def loaded_model_digest(self) -> str:
        return self.backend.model_digest

    def train_step(self, batch: Sequence[object]) -> float:
        self.steps += 1
        self.backend.batches.append(tuple(batch))
        if self.backend.fail_on == "step":
            raise ValueError(f"bad example: {batch[0]}")
        if self.backend.egress_on == "step":
            socket.create_connection(("192.0.2.1", 9), timeout=0.01)
        rate = self.plan.optimizer.learning_rate
        for position, example in enumerate(batch):
            value = _example_value(example)
            for values in self.state.values():
                index = (self.steps * 7 + position) % len(values)
                values[index] = values[index] * 0.5 + value * rate
        return self.backend.loss

    def adapter_delta(self) -> Mapping[str, object]:
        if self.backend.fail_on == "delta":
            raise RuntimeError(EXAMPLE_MARKER)
        delta: dict[str, object] = {
            item.name: FederatedAdapterTensor.from_values(
                item.shape, item.dtype, self.state[item.name]
            )
            for item in self.plan.parameters
        }
        if self.backend.mutate_delta is not None:
            delta = self.backend.mutate_delta(delta)
        return delta

    def close(self) -> None:
        self.closed = True
        self.backend.closed += 1


@dataclass
class FakeBackend:
    backend_kind: FederatedTrainingBackend = FederatedTrainingBackend.TORCH
    model_digest: str = SYNTHETIC_MODEL_DIGEST
    loss: object = 0.25
    fail_on: str | None = None
    egress_on: str | None = None
    mutate_delta: Callable[[dict[str, object]], dict[str, object]] | None = None
    plans: list[FederatedLocalTrainingPlan] = field(default_factory=list)
    batches: list[tuple[object, ...]] = field(default_factory=list)
    opened: int = 0
    closed: int = 0

    def open_session(self, plan: FederatedLocalTrainingPlan) -> FakeSession:
        self.opened += 1
        self.plans.append(plan)
        return FakeSession(self, plan)


@dataclass
class ScaleTransform:
    """Stand-in for a clipping or noise hook; it only rescales values."""

    mechanism: FederatedMechanism
    factor: float = 0.5
    contexts: list[FederatedUpdateTransformContext] = field(default_factory=list)
    output: Callable[[dict[str, object]], dict[str, object]] | None = None
    fail: bool = False

    def apply(self, delta, *, context):
        self.contexts.append(context)
        if self.fail:
            raise RuntimeError(EXAMPLE_MARKER)
        scaled: dict[str, object] = {
            name: FederatedAdapterTensor.from_values(
                tensor.shape,
                tensor.dtype,
                [value * self.factor for value in tensor.to_values()],
            )
            for name, tensor in delta.items()
        }
        return self.output(scaled) if self.output is not None else scaled


# --- Helpers ----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _examples(count: int = 120) -> list[str]:
    return [EXAMPLE_MARKER] + [f"synthetic note {index}" for index in range(1, count)]


def _capabilities(**changes: Any) -> FederatedClientCapabilities:
    values: dict[str, Any] = {
        "protocol_versions": ("v1",),
        "mechanisms": tuple(FederatedMechanism),
        "training_backends": (FederatedTrainingBackend.TORCH,),
        "adapter_formats": (FederatedAdapterFormat.DENSE,),
        "resource_class": FederatedResourceClass.SMALL,
        "deterministic_kernels": True,
        "example_count_band": FederatedExampleCountBand.FROM_100_TO_999,
        "privacy_limits": FederatedPrivacyLimits(
            minimum_group_size=10,
            requires_clipping=True,
            requires_dp_noise=True,
            max_epsilon=8.0,
            max_delta=1e-5,
        ),
    }
    values.update(changes)
    return FederatedClientCapabilities(**values)


def _config(**changes: Any) -> FederatedLocalTrainingConfig:
    values: dict[str, Any] = {
        "base_model": LocalTrainingAsset("synthetic-base", "synthetic/base-model"),
        "adapter": ParameterEfficientAdapterConfig(
            rank=4, alpha=8, dropout=0.0, target_modules=("query", "value")
        ),
        "max_local_examples": 1_000,
        "max_local_steps": 100,
        "seed": SEED,
    }
    values.update(changes)
    return FederatedLocalTrainingConfig(**values)


def _transforms() -> tuple[ScaleTransform, ScaleTransform]:
    return ScaleTransform(_CLIP, 0.5), ScaleTransform(_NOISE, 1.0)


def _trainer(
    backend: FakeBackend | None = None,
    *,
    transforms: Sequence[object] | None = None,
    **config: Any,
) -> FederatedLocalAdapterTrainer:
    return FederatedLocalAdapterTrainer(
        backend=backend or FakeBackend(),
        config=_config(**config),
        transforms=_transforms() if transforms is None else transforms,
    )


def _train(
    trainer: FederatedLocalAdapterTrainer | None = None,
    *,
    manifest: FederatedRoundManifest | None = None,
    **overrides: Any,
):
    manifest = manifest or synthetic_round_manifest()
    arguments: dict[str, Any] = {
        "expected_manifest_digest": manifest.digest,
        "profile": DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        "lifecycle": COLLECTING,
        "now": INSIDE_WINDOW,
        "capabilities": _capabilities(),
        "examples": _examples(),
    }
    payload = overrides.pop("manifest_payload", manifest.to_json())
    arguments.update(overrides)
    return (trainer or _trainer()).train(payload, **arguments)


def _refusal(call: Callable[[], object], code: str) -> FederatedLocalTrainingError:
    with pytest.raises(FederatedLocalTrainingError) as caught:
        call()
    error = caught.value
    assert error.code == code
    assert error.code in FEDERATED_LOCAL_TRAINER_ERROR_CODES
    assert error.__cause__ is None
    assert error.__context__ is None
    assert EXAMPLE_MARKER not in str(error)
    return error


def _unclipped_manifest() -> FederatedRoundManifest:
    return synthetic_round_manifest(
        update_policy=synthetic_update_policy(require_clipped=False),
        privacy=FederatedRoundPrivacy(minimum_group_size=10),
    )


def _open_limits() -> FederatedPrivacyLimits:
    return FederatedPrivacyLimits(
        minimum_group_size=10, requires_clipping=False, requires_dp_noise=False
    )


def _leaves(value: object) -> list[object]:
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in _leaves(item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


# --- Training and the outbound update ---------------------------------------


def test_trains_and_emits_only_the_declared_delta_and_value_free_report() -> None:
    backend = FakeBackend()
    clip, noise = _transforms()
    manifest = synthetic_round_manifest()
    result = _train(_trainer(backend, transforms=(clip, noise)), manifest=manifest)

    update = result.update
    policy = manifest.update_policy
    assert list(update.delta) == [item.name for item in policy.parameters]
    assert result.local_steps == 8
    assert result.example_count == 120
    assert backend.opened == backend.closed == 1
    assert [len(batch) for batch in backend.batches] == [16] * 7 + [8]
    assert sorted(item for batch in backend.batches for item in batch) == sorted(
        _examples()
    )

    report = update.report.to_dict()
    assert set(report) == {
        "schema_version",
        "round_manifest_digest",
        "capabilities_digest",
        "training_backend",
        "applied_mechanisms",
        "deferred_mechanisms",
        "example_count_band",
        "update_metadata",
    }
    assert report["schema_version"] == FEDERATED_LOCAL_UPDATE_SCHEMA_VERSION
    assert report["round_manifest_digest"] == manifest.digest
    assert report["capabilities_digest"] == _capabilities().digest
    assert report["training_backend"] == "torch"
    assert report["applied_mechanisms"] == ["l2_update_clipping", "gaussian_dp_noise"]
    assert report["deferred_mechanisms"] == []
    assert report["example_count_band"] == "100_to_999"

    payload = update.encode_delta()
    assert payload.startswith(b"OMFU")
    assert update.metadata.update_digest == digest_federated_update(payload)
    assert update.metadata.update_digest == adapter_update_digest(update.delta)
    assert update.metadata.clipped is True
    assert update.metadata.total_elements == 128
    reparsed = FederatedUpdateMetadata.from_json(
        update.metadata.to_json(), policy=policy
    )
    assert reparsed == update.metadata
    assert decode_adapter_update(payload, parameters=policy.parameters) == dict(
        update.delta
    )
    assert json.loads(update.report.to_json()) == report


def test_the_sent_update_is_admitted_against_its_declared_metadata() -> None:
    result = _train(_trainer(transforms=_transforms()))
    update = result.update
    fingerprint = fingerprint_update_schema(update.metadata)

    admission = admit_federated_update(
        update.metadata, update.encode_delta(), expected_schema_fingerprint=fingerprint
    )
    assert admission.update_digest == update.metadata.update_digest
    assert admission.encoding_version == FEDERATED_UPDATE_ENCODING_VERSION
    assert admission.total_elements == update.metadata.total_elements

    # Negative controls: flipped tensor bytes and the local safetensors file
    # are both refused against the same declaration.
    tampered = bytearray(update.encode_delta())
    tampered[-1] ^= 0x01
    with pytest.raises(FederatedUpdateEncodingError) as caught:
        admit_federated_update(
            update.metadata, bytes(tampered), expected_schema_fingerprint=fingerprint
        )
    assert caught.value.reason_code.value == "update_digest_mismatch"
    with pytest.raises(FederatedUpdateEncodingError) as caught:
        admit_federated_update(
            update.metadata,
            encode_adapter_delta(update.delta),
            expected_schema_fingerprint=fingerprint,
        )
    assert caught.value.reason_code.value == "invalid_magic"


def test_backend_plan_comes_from_the_manifest_and_local_config() -> None:
    backend = FakeBackend()
    manifest = synthetic_round_manifest()
    _train(_trainer(backend), manifest=manifest)

    (plan,) = backend.plans
    assert plan.round_manifest_digest == manifest.digest
    assert plan.model_digest == manifest.update_policy.model_digest
    assert plan.parameters == manifest.update_policy.parameters
    assert plan.optimizer == manifest.optimizer
    assert plan.schedule.epochs == manifest.optimizer.local_epochs
    assert plan.schedule.batch_size == manifest.optimizer.batch_size
    assert plan.schedule.learning_rate == manifest.optimizer.learning_rate
    assert plan.example_count == 120
    assert plan.planned_steps == 8
    assert plan.adapter.rank == 4
    assert "schedule" not in repr(plan)
    assert "base-model" not in repr(plan)


def test_transforms_run_in_order_with_a_seedless_context() -> None:
    clip, noise = _transforms()
    _train(_trainer(transforms=(clip, noise)))

    (context,) = clip.contexts
    assert noise.contexts == [context]
    assert context.privacy == synthetic_round_manifest().privacy
    assert context.local_steps == 8
    assert context.example_count == 120
    assert not any("seed" in name for name in FederatedUpdateTransformContext.__slots__)


def test_round_without_privacy_transforms_trains_unclipped() -> None:
    manifest = _unclipped_manifest()
    result = _train(
        _trainer(transforms=()),
        manifest=manifest,
        capabilities=_capabilities(privacy_limits=_open_limits()),
    )

    assert result.update.metadata.clipped is False
    assert result.update.report.applied_mechanisms == ()


def test_training_is_deterministic_and_seeded_per_round() -> None:
    first, second = FakeBackend(), FakeBackend()
    one = _train(_trainer(first))
    two = _train(_trainer(second))

    assert one.update.encode_delta() == two.update.encode_delta()
    assert one.update.report == two.update.report
    assert first.batches == second.batches
    assert first.plans[0].schedule.seed == second.plans[0].schedule.seed

    reseeded = FakeBackend()
    other_seed = _train(_trainer(reseeded, seed=SEED + 1))
    assert reseeded.batches != first.batches
    assert reseeded.plans[0].schedule.seed != first.plans[0].schedule.seed
    assert other_seed.update.metadata.update_digest != one.update.metadata.update_digest

    next_round = FakeBackend()
    _train(
        _trainer(next_round),
        manifest=synthetic_round_manifest(expected_metrics=("direct_id_recall",)),
    )
    assert next_round.batches != first.batches


def test_every_epoch_visits_each_example_once_in_a_new_order() -> None:
    backend = FakeBackend()
    manifest = synthetic_round_manifest(
        optimizer=FederatedOptimizerSettings(
            name=FederatedOptimizer.ADAMW,
            learning_rate=0.001,
            weight_decay=0.01,
            local_epochs=2,
            batch_size=40,
        )
    )
    result = _train(_trainer(backend), manifest=manifest)

    assert result.local_steps == 6
    first = [item for batch in backend.batches[:3] for item in batch]
    second = [item for batch in backend.batches[3:] for item in batch]
    assert sorted(first) == sorted(second) == sorted(_examples())
    assert first != second


def test_seed_paths_examples_and_counts_never_leave_the_site() -> None:
    backend = FakeBackend()
    result = _train(_trainer(backend))
    derived = str(backend.plans[0].schedule.seed)
    outbound = result.update.report.to_json()
    texts = (outbound, repr(result), repr(result.update), repr(_config()))
    payload = result.update.encode_delta()

    for text in texts:
        assert str(SEED) not in text
        assert derived not in text
        assert "base-model" not in text
    leaves = _leaves(result.update.report.to_dict())
    assert result.example_count not in leaves
    assert result.local_steps not in leaves
    assert EXAMPLE_MARKER.encode("utf-8") not in payload
    assert "data=" not in repr(result.update.delta)
    forbidden = {case.field for case in FORBIDDEN_FIELD_CASES}
    assert not forbidden & _keys(result.update.report.to_dict())
    for case in FORBIDDEN_FIELD_CASES:
        if case.marker is not None:
            assert all(case.marker not in text for text in texts)


def test_trainer_class_warns_once_as_experimental() -> None:
    with pytest.warns(OpenMedExperimentalWarning, match="private_learning"):
        _trainer()
    with warnings.catch_warnings():
        warnings.simplefilter("error", OpenMedExperimentalWarning)
        _trainer()


# --- The round contract is verified before training -------------------------


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"expected_manifest_digest": "sha256:" + "f" * 64}, "digest_mismatch"),
        ({"manifest_payload": "{}"}, "invalid_fields"),
        (
            {"lifecycle": FederatedRoundLifecycle(state=FederatedRoundState.PLANNED)},
            "not_executable_state",
        ),
        ({"now": SYNTHETIC_ROUND_START}, "outside_submission_window"),
    ],
)
def test_round_manifest_is_verified_before_any_session(overrides, code) -> None:
    backend = FakeBackend()
    with pytest.raises(FederatedRoundManifestError) as caught:
        _train(_trainer(backend), **overrides)
    assert caught.value.code == code
    assert backend.opened == 0


def test_capability_profile_support_is_required() -> None:
    backend = FakeBackend()
    with pytest.raises(FederatedCapabilityError) as caught:
        _train(_trainer(backend), capabilities=_capabilities(protocol_versions=("v2",)))
    assert caught.value.code == "unsupported_protocol_version"
    assert backend.opened == 0


@pytest.mark.parametrize(
    ("capabilities", "config", "code"),
    [
        (
            {"training_backends": (FederatedTrainingBackend.MLX,)},
            {},
            "unsupported_training_backend",
        ),
        ({"deterministic_kernels": False}, {}, "nondeterministic_kernels"),
        (
            {
                "privacy_limits": FederatedPrivacyLimits(
                    minimum_group_size=20,
                    requires_clipping=True,
                    requires_dp_noise=False,
                )
            },
            {},
            "privacy_limits_not_met",
        ),
        (
            {
                "privacy_limits": FederatedPrivacyLimits(
                    minimum_group_size=10,
                    requires_clipping=True,
                    requires_dp_noise=True,
                    max_epsilon=4.0,
                    max_delta=1e-5,
                )
            },
            {},
            "privacy_limits_not_met",
        ),
        (
            {
                "privacy_limits": FederatedPrivacyLimits(
                    minimum_group_size=10,
                    requires_clipping=True,
                    requires_dp_noise=True,
                    max_epsilon=8.0,
                    max_delta=1e-7,
                )
            },
            {},
            "privacy_limits_not_met",
        ),
    ],
)
def test_capability_envelope_must_fit_the_round(capabilities, config, code) -> None:
    backend = FakeBackend()
    _refusal(
        lambda: _train(
            _trainer(backend, **config), capabilities=_capabilities(**capabilities)
        ),
        code,
    )
    assert backend.opened == 0


def test_nondeterministic_client_may_opt_out_of_the_kernel_requirement() -> None:
    result = _train(
        _trainer(require_deterministic_kernels=False),
        capabilities=_capabilities(deterministic_kernels=False),
    )
    assert result.local_steps == 8


def test_site_that_requires_noise_refuses_a_noiseless_round() -> None:
    backend = FakeBackend()
    manifest = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    _refusal(
        lambda: _train(
            _trainer(backend, transforms=(ScaleTransform(_CLIP),)), manifest=manifest
        ),
        "privacy_limits_not_met",
    )
    assert backend.opened == 0


@pytest.mark.parametrize(
    ("transforms", "code"),
    [
        ((), "missing_update_transform"),
        ((ScaleTransform(_CLIP),), "missing_update_transform"),
        ((ScaleTransform(_NOISE),), "missing_update_transform"),
        (
            (ScaleTransform(_NOISE), ScaleTransform(_CLIP)),
            "unexpected_update_transform",
        ),
        (
            (ScaleTransform(_CLIP), ScaleTransform(_CLIP), ScaleTransform(_NOISE)),
            "unexpected_update_transform",
        ),
        (
            (
                ScaleTransform(_CLIP),
                ScaleTransform(_NOISE),
                ScaleTransform(FederatedMechanism.PARAMETER_ALLOWLIST),
            ),
            "unexpected_update_transform",
        ),
    ],
)
def test_privacy_mechanisms_need_exactly_the_matching_hooks(transforms, code) -> None:
    backend = FakeBackend()
    _refusal(lambda: _train(_trainer(backend, transforms=transforms)), code)
    assert backend.opened == 0


def _deferred_trainer(
    placement: object, *transforms: object, backend: FakeBackend | None = None
) -> FederatedLocalAdapterTrainer:
    return FederatedLocalAdapterTrainer(
        backend=backend or FakeBackend(),
        config=_config(),
        transforms=transforms,
        noise_placement=placement,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "placement", [FederatedDpPlacement.DISTRIBUTED, FederatedDpPlacement.CENTRAL]
)
def test_noise_added_later_is_reported_as_deferred_not_applied(placement) -> None:
    clip = ScaleTransform(_CLIP, 0.5)
    result = _train(_deferred_trainer(placement, clip))
    report = result.update.report
    assert report.applied_mechanisms == (_CLIP,)
    assert report.deferred_mechanisms == (_NOISE,)
    assert report.to_dict()["applied_mechanisms"] == ["l2_update_clipping"]
    assert report.to_dict()["deferred_mechanisms"] == ["gaussian_dp_noise"]
    assert result.update.metadata.clipped is True
    # Only the clipping hook touched the delta.
    clip_only, _ = _transforms()
    local = _train(_trainer(transforms=(clip_only, ScaleTransform(_NOISE, 1.0))))
    assert result.update.encode_delta() == local.update.encode_delta()
    assert len(clip.contexts) == 1
    by_value = _train(_deferred_trainer(placement.value, ScaleTransform(_CLIP, 0.5)))
    assert by_value.update.report == report


def test_deferred_noise_refuses_a_noise_hook_and_an_unnoised_round() -> None:
    backend = FakeBackend()
    # Both a hook and a later stage would add the noise twice.
    _refusal(
        lambda: _train(
            _deferred_trainer(
                FederatedDpPlacement.DISTRIBUTED,
                ScaleTransform(_CLIP),
                ScaleTransform(_NOISE),
                backend=backend,
            )
        ),
        "unexpected_update_transform",
    )
    _refusal(
        lambda: _train(_deferred_trainer("distributed", backend=backend)),
        "missing_update_transform",
    )
    unnoised = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    _refusal(
        lambda: _train(
            _deferred_trainer("central", ScaleTransform(_CLIP), backend=backend),
            manifest=unnoised,
            capabilities=_capabilities(
                privacy_limits=FederatedPrivacyLimits(
                    minimum_group_size=10,
                    requires_clipping=True,
                    requires_dp_noise=False,
                )
            ),
        ),
        "noise_placement_mismatch",
    )
    assert backend.opened == 0
    for placement in ("none", FederatedDpPlacement.NONE, "local", 3, True):
        _refusal(
            lambda placement=placement: _deferred_trainer(
                placement, ScaleTransform(_CLIP)
            ),
            "invalid_config",
        )


def test_unclipped_round_rejects_a_privacy_transform() -> None:
    _refusal(
        lambda: _train(
            _trainer(transforms=(ScaleTransform(_CLIP),)),
            manifest=_unclipped_manifest(),
            capabilities=_capabilities(privacy_limits=_open_limits()),
        ),
        "unexpected_update_transform",
    )


def test_invalid_hooks_and_config_are_refused() -> None:
    _refusal(
        lambda: FederatedLocalAdapterTrainer(backend=object(), config=_config()),
        "invalid_backend",
    )
    _refusal(
        lambda: FederatedLocalAdapterTrainer(
            backend=FakeBackend(), config=_config(), transforms=(object(),)
        ),
        "invalid_update_transform",
    )
    _refusal(
        lambda: FederatedLocalAdapterTrainer(backend=FakeBackend(), config=object()),
        "invalid_config",
    )
    _refusal(
        lambda: _train(_trainer(transforms=(ScaleTransform("l2_update_clipping"),))),
        "invalid_update_transform",
    )
    _refusal(
        lambda: _train(_trainer(FakeBackend(backend_kind="torch"))), "invalid_backend"
    )
    for changes in (
        {"max_local_examples": 0},
        {"max_local_steps": True},
        {"seed": -1},
        {"require_deterministic_kernels": 1},
        {"base_model": "synthetic/base-model"},
    ):
        _refusal(lambda changes=changes: _config(**changes), "invalid_config")
    with pytest.raises(AdapterTrainingRecipeError):
        LocalTrainingAsset("synthetic-base", "https://placeholder.invalid/model")


# --- Local example and step limits ------------------------------------------


@pytest.mark.parametrize(
    ("examples", "config", "code"),
    [
        (_examples(121), {"max_local_examples": 120}, "local_example_limit_exceeded"),
        ([], {}, "no_local_examples"),
        (_examples(99), {}, "example_count_below_cohort_minimum"),
        (_examples(), {"max_local_steps": 7}, "local_step_limit_exceeded"),
        ("synthetic note", {}, "invalid_examples"),
        ({"synthetic": "note"}, {}, "invalid_examples"),
        (42, {}, "invalid_examples"),
    ],
)
def test_local_limits_are_enforced_before_training(examples, config, code) -> None:
    backend = FakeBackend()
    _refusal(lambda: _train(_trainer(backend, **config), examples=examples), code)
    assert backend.opened == 0


def test_example_limit_is_inclusive_and_unreadable_sources_are_value_free() -> None:
    assert _train(_trainer(max_local_examples=120)).example_count == 120

    def broken():
        yield "synthetic note"
        raise RuntimeError(EXAMPLE_MARKER)

    _refusal(lambda: _train(examples=broken()), "invalid_examples")


# --- Backend contract -------------------------------------------------------


def test_wrong_base_model_is_refused_before_any_step() -> None:
    backend = FakeBackend(model_digest="sha256:" + "e" * 64)
    _refusal(lambda: _train(_trainer(backend)), "model_digest_mismatch")
    assert backend.batches == []
    assert backend.closed == 1


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), "0.1", None])
def test_non_finite_or_missing_loss_aborts(loss) -> None:
    backend = FakeBackend(loss=loss)
    _refusal(lambda: _train(_trainer(backend)), "non_finite_loss")
    assert len(backend.batches) == 1
    assert backend.closed == 1


@pytest.mark.parametrize("stage", ["open", "step", "delta"])
def test_backend_failures_are_value_free_and_close_the_session(stage) -> None:
    backend = FakeBackend(fail_on=stage)
    error = _refusal(lambda: _train(_trainer(backend)), "backend_failed")
    assert "synthetic note" not in str(error)
    assert backend.closed == (0 if stage == "open" else 1)


def _with_extra(name: str) -> Callable[[dict[str, object]], dict[str, object]]:
    def mutate(delta: dict[str, object]) -> dict[str, object]:
        delta[name] = FederatedAdapterTensor.from_values((2,), "float32", [0.0, 0.0])
        return delta

    return mutate


def _replace(value: object) -> Callable[[dict[str, object]], dict[str, object]]:
    def mutate(delta: dict[str, object]) -> dict[str, object]:
        delta["adapter.lora_A.weight"] = value
        return delta

    return mutate


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (_with_extra("base.encoder.weight"), "undeclared_parameter"),
        (_with_extra("optimizer.state.exp_avg"), "undeclared_parameter"),
        (_with_extra("gradients.per_example"), "undeclared_parameter"),
        (lambda delta: {1: value for value in delta.values()}, "undeclared_parameter"),
        (lambda delta: dict(list(delta.items())[:1]), "missing_parameter"),
        (
            _replace(
                FederatedAdapterTensor.from_values((16, 4), "float32", [0.0] * 64)
            ),
            "tensor_mismatch",
        ),
        (
            _replace(
                FederatedAdapterTensor.from_values((4, 16), "float64", [0.0] * 64)
            ),
            "tensor_mismatch",
        ),
        (
            _replace(
                FederatedAdapterTensor.from_values(
                    (4, 16), "float32", [float("nan")] + [0.0] * 63
                )
            ),
            "non_finite_update",
        ),
        (_replace([EXAMPLE_MARKER]), "tensor_mismatch"),
        (lambda delta: [EXAMPLE_MARKER], "tensor_mismatch"),
    ],
)
def test_only_declared_finite_tensors_may_leave(mutate, code) -> None:
    _refusal(lambda: _train(_trainer(FakeBackend(mutate_delta=mutate))), code)


@pytest.mark.parametrize(
    ("transform", "code"),
    [
        (ScaleTransform(_NOISE, fail=True), "update_transform_failed"),
        (
            ScaleTransform(_NOISE, output=_with_extra("noise.seed")),
            "undeclared_parameter",
        ),
        (ScaleTransform(_NOISE, factor=float("inf")), "non_finite_update"),
    ],
)
def test_transform_outputs_are_revalidated(transform, code) -> None:
    _refusal(
        lambda: _train(_trainer(transforms=(ScaleTransform(_CLIP), transform))), code
    )


@pytest.mark.parametrize("stage", ["open", "step"])
def test_network_egress_is_blocked_for_the_whole_session(stage) -> None:
    original = (socket.socket, socket.create_connection)
    backend = FakeBackend(egress_on=stage)
    _refusal(lambda: _train(_trainer(backend)), "network_egress_attempted")
    assert (socket.socket, socket.create_connection) == original


# --- Adapter tensors and the delta encoding ---------------------------------


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_tensor_values_round_trip_and_finiteness(dtype) -> None:
    values = [0.0, 0.5, -2.0, 1.25]
    tensor = FederatedAdapterTensor.from_values((2, 2), dtype, values)
    assert tensor.to_values() == tuple(values)
    assert tensor.nbytes == 4 * FEDERATED_ADAPTER_DTYPE_ITEMSIZES[dtype]
    assert tensor.all_finite() is True
    assert "data" not in repr(tensor)
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert (
            FederatedAdapterTensor.from_values((2,), dtype, [1.0, bad]).all_finite()
            is False
        )


@pytest.mark.parametrize(
    ("dtype", "largest"),
    [
        ("float16", 65504.0),
        ("bfloat16", 1e38),
        ("float32", struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]),
        ("float64", 1.7976931348623157e308),
    ],
)
def test_largest_finite_values_are_finite(dtype, largest) -> None:
    tensor = FederatedAdapterTensor.from_values((2,), dtype, [largest, -largest])
    assert tensor.all_finite() is True


def test_bfloat16_rounds_to_nearest_even() -> None:
    values = [1.0, 1.00390625, 1.01171875, -3.0]
    tensor = FederatedAdapterTensor.from_values((4,), "bfloat16", values)
    assert tensor.to_values() == (1.0, 1.0, 1.015625, -3.0)
    nan = FederatedAdapterTensor.from_values((1,), "bfloat16", [float("nan")])
    assert nan.all_finite() is False


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (((), "float32", b""), "shape"),
        (((0,), "float32", b""), "shape"),
        (((2,), "int8", b"\x00\x00"), "dtype"),
        (((2,), "float32", b"\x00" * 7), "bytes"),
        (((2,), "float32", bytearray(8)), "bytes"),
    ],
)
def test_invalid_tensors_are_refused(arguments, message) -> None:
    error = _refusal(lambda: FederatedAdapterTensor(*arguments), "tensor_mismatch")
    assert message in str(error)


def test_tensor_values_must_fit_the_dtype() -> None:
    _refusal(
        lambda: FederatedAdapterTensor.from_values((1,), "float16", [70000.0]),
        "tensor_mismatch",
    )
    _refusal(
        lambda: FederatedAdapterTensor.from_values((1,), "float32", ["0.5"]),
        "tensor_mismatch",
    )
    _refusal(
        lambda: FederatedAdapterTensor.from_values((2,), "float32", [0.5]),
        "tensor_mismatch",
    )


def _small_parameters() -> tuple[FederatedParameterMetadata, ...]:
    return (
        FederatedParameterMetadata("adapter.lora_A.weight", (2, 2), "float32"),
        FederatedParameterMetadata("adapter.lora_B.weight", (2,), "bfloat16"),
    )


def _small_delta() -> dict[str, FederatedAdapterTensor]:
    return {
        "adapter.lora_B.weight": FederatedAdapterTensor.from_values(
            (2,), "bfloat16", [1.0, -0.5]
        ),
        "adapter.lora_A.weight": FederatedAdapterTensor.from_values(
            (2, 2), "float32", [0.0, 0.5, -1.0, 2.0]
        ),
    }


def test_delta_encoding_is_canonical_safetensors_layout() -> None:
    delta = _small_delta()
    payload = encode_adapter_delta(delta)
    reordered = encode_adapter_delta(dict(reversed(list(delta.items()))))

    assert payload == reordered
    size = int.from_bytes(payload[:8], "little")
    assert size % 8 == 0
    header = json.loads(payload[8 : 8 + size])
    assert header == {
        "__metadata__": {
            "openmed.schema": "openmed.training.federated.adapter_delta.v1"
        },
        "adapter.lora_A.weight": {
            "data_offsets": [0, 16],
            "dtype": "F32",
            "shape": [2, 2],
        },
        "adapter.lora_B.weight": {
            "data_offsets": [16, 20],
            "dtype": "BF16",
            "shape": [2],
        },
    }
    assert len(payload) == 8 + size + 20
    assert "sha256:" + hashlib.sha256(payload).hexdigest() == GOLDEN_DELTA_DIGEST
    decoded = decode_adapter_delta(payload, parameters=_small_parameters())
    assert list(decoded) == ["adapter.lora_A.weight", "adapter.lora_B.weight"]
    assert dict(decoded) == delta


def test_update_encoding_is_the_canonical_omfu_layout() -> None:
    delta = _small_delta()
    encoded = encode_adapter_update(delta)

    assert encoded == encode_adapter_update(dict(reversed(list(delta.items()))))
    assert encoded == (
        b"OMFU"
        + struct.pack("<HH", 1, 2)
        + struct.pack("<H", 21)
        + b"adapter.lora_A.weight"
        + struct.pack("<BB", 3, 2)
        + struct.pack("<II", 2, 2)
        + struct.pack("<Q", 16)
        + delta["adapter.lora_A.weight"].data
        + struct.pack("<H", 21)
        + b"adapter.lora_B.weight"
        + struct.pack("<BB", 2, 1)
        + struct.pack("<I", 2)
        + struct.pack("<Q", 4)
        + delta["adapter.lora_B.weight"].data
    )
    domain = FEDERATED_UPDATE_ENCODING_VERSION.encode("ascii") + b"\0"
    expected = "sha256:" + hashlib.sha256(domain + encoded).hexdigest()
    assert adapter_update_digest(delta) == expected == GOLDEN_UPDATE_DIGEST
    # The sent update and the local file never share a digest.
    assert adapter_update_digest(delta) != GOLDEN_DELTA_DIGEST
    decoded = decode_adapter_update(encoded, parameters=_small_parameters())
    assert list(decoded) == ["adapter.lora_A.weight", "adapter.lora_B.weight"]
    assert dict(decoded) == delta


def _update(**changes: Any) -> bytes:
    from openmed.training.federated_update_encoding import encode_federated_update

    tensors: dict[str, Any] = {
        name: (tensor.dtype, tensor.shape, tensor.data)
        for name, tensor in _small_delta().items()
    }
    tensors.update(changes)
    return encode_federated_update(
        {name: value for name, value in tensors.items() if value is not None}
    )


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (b"", "invalid_adapter_delta"),
        (encode_adapter_update(_small_delta())[:-1], "invalid_adapter_delta"),
        (encode_adapter_update(_small_delta()) + b"\x00", "invalid_adapter_delta"),
        (encode_adapter_delta(_small_delta()), "invalid_adapter_delta"),
        (bytearray(encode_adapter_update(_small_delta())), "invalid_adapter_delta"),
        (
            _update(**{"base.weight": ("float32", (1,), b"\x00" * 4)}),
            "undeclared_parameter",
        ),
        (_update(**{"adapter.lora_B.weight": None}), "missing_parameter"),
        (
            _update(**{"adapter.lora_B.weight": ("float32", (2,), b"\x00" * 8)}),
            "tensor_mismatch",
        ),
        (
            _update(**{"adapter.lora_A.weight": ("float32", (4,), b"\x00" * 16)}),
            "tensor_mismatch",
        ),
        (
            _update(
                **{
                    "adapter.lora_A.weight": (
                        "float32",
                        (2, 2),
                        struct.pack("<4f", 0.0, float("nan"), 0.0, 0.0),
                    )
                }
            ),
            "non_finite_update",
        ),
    ],
)
def test_update_decoding_fails_closed(payload, code) -> None:
    _refusal(
        lambda: decode_adapter_update(payload, parameters=_small_parameters()), code
    )


def test_update_encoding_refuses_what_the_canonical_layout_cannot_hold() -> None:
    tensor = _small_delta()["adapter.lora_B.weight"]
    for delta in ({}, {"adapter.lora_A.weight": [0.0]}, {"no spaces allowed": tensor}):
        _refusal(
            lambda delta=delta: encode_adapter_update(delta), "invalid_adapter_delta"
        )
    with pytest.raises(TypeError):
        decode_adapter_update(encode_adapter_update(_small_delta()), parameters=())


def _encoded(header: dict[str, Any], body: bytes, *, pad: bool = True) -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if pad:
        raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + body


def _header(**changes: Any) -> dict[str, Any]:
    header = {
        "__metadata__": {
            "openmed.schema": "openmed.training.federated.adapter_delta.v1"
        },
        "adapter.lora_A.weight": {
            "data_offsets": [0, 16],
            "dtype": "F32",
            "shape": [2, 2],
        },
        "adapter.lora_B.weight": {
            "data_offsets": [16, 20],
            "dtype": "BF16",
            "shape": [2],
        },
    }
    header.update(changes)
    return {key: value for key, value in header.items() if value is not None}


_BODY = encode_adapter_delta(_small_delta())[-20:]


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (b"", "invalid_adapter_delta"),
        (encode_adapter_delta(_small_delta())[:-1], "invalid_adapter_delta"),
        (encode_adapter_delta(_small_delta()) + b"\x00", "invalid_adapter_delta"),
        (_encoded(_header(), _BODY, pad=False), "invalid_adapter_delta"),
        ((1 << 40).to_bytes(8, "little") + b"{}", "invalid_adapter_delta"),
        (b"\x08" + b"\x00" * 7 + b"\xff" * 8 + _BODY, "invalid_adapter_delta"),
        (_encoded(_header(__metadata__=None), _BODY), "invalid_adapter_delta"),
        (
            _encoded(_header(__metadata__={"openmed.schema": "other"}), _BODY),
            "invalid_adapter_delta",
        ),
        (
            _encoded(
                _header(
                    **{
                        "base.weight": {
                            "data_offsets": [20, 24],
                            "dtype": "F32",
                            "shape": [1],
                        }
                    }
                ),
                _BODY + b"\x00" * 4,
            ),
            "undeclared_parameter",
        ),
        (
            _encoded(_header(**{"adapter.lora_B.weight": None}), _BODY[:16]),
            "missing_parameter",
        ),
        (
            _encoded(
                _header(
                    **{
                        "adapter.lora_B.weight": {
                            "data_offsets": [16, 24],
                            "dtype": "F32",
                            "shape": [2],
                        }
                    }
                ),
                _BODY[:16] + b"\x00" * 8,
            ),
            "tensor_mismatch",
        ),
        (
            _encoded(
                _header(
                    **{
                        "adapter.lora_A.weight": {
                            "data_offsets": [0.0, 16],
                            "dtype": "F32",
                            "shape": [2, 2],
                        }
                    }
                ),
                _BODY,
            ),
            "invalid_adapter_delta",
        ),
        (
            _encoded(
                _header(
                    **{
                        "adapter.lora_A.weight": {
                            "data_offsets": [4, 20],
                            "dtype": "F32",
                            "shape": [2, 2],
                        }
                    }
                ),
                _BODY,
            ),
            "invalid_adapter_delta",
        ),
        (
            _encoded(
                _header(), struct.pack("<4f", 0.0, float("nan"), 0.0, 0.0) + _BODY[16:]
            ),
            "non_finite_update",
        ),
    ],
)
def test_decoding_fails_closed(payload, code) -> None:
    _refusal(
        lambda: decode_adapter_delta(payload, parameters=_small_parameters()), code
    )


def test_decoding_rejects_duplicate_header_keys() -> None:
    raw = (
        b'{"__metadata__":{"openmed.schema":"openmed.training.federated.adapter_delta.v1"},'
        b'"adapter.lora_A.weight":{"data_offsets":[0,16],"dtype":"F32","shape":[2,2]},'
        b'"adapter.lora_A.weight":{"data_offsets":[0,16],"dtype":"F32","shape":[2,2]}}'
    )
    raw += b" " * (-len(raw) % 8)
    payload = len(raw).to_bytes(8, "little") + raw + _BODY
    _refusal(
        lambda: decode_adapter_delta(payload, parameters=_small_parameters()),
        "invalid_adapter_delta",
    )


def test_encoding_requires_named_tensors() -> None:
    for delta in (
        {},
        {"adapter.lora_A.weight": [0.0]},
        {1: _small_delta()["adapter.lora_B.weight"]},
    ):
        _refusal(
            lambda delta=delta: encode_adapter_delta(delta), "invalid_adapter_delta"
        )
    with pytest.raises(TypeError):
        decode_adapter_delta(encode_adapter_delta(_small_delta()), parameters=())


def test_trainer_error_is_rooted_and_keeps_its_code() -> None:
    error = FederatedLocalTrainingError("backend_failed", "backend failed")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "backend_failed"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored)) == (error.code, str(error))


def test_trainer_module_imports_no_training_framework() -> None:
    script = (
        "import sys\n"
        "import openmed.training.federated.local_trainer\n"
        "heavy = ('torch', 'transformers', 'peft', 'accelerate', 'flwr')\n"
        "print(','.join(name for name in heavy if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""
