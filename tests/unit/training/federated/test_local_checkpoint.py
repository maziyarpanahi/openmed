"""Offline tests for resuming local federated training from checkpoints.

A toy momentum optimizer stands in for a training framework, and a toy
authenticated cipher stands in for the site's key provider. Everything is
synthetic.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from openmed.training.adapters.recipe import (
    LocalTrainingAsset,
    ParameterEfficientAdapterConfig,
)
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.local_checkpoint import (
    FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION,
    AesGcmCheckpointCipher,
    FederatedTrainingCheckpointer,
    FederatedUnknownExpenditurePolicy,
    LocalDirectoryCheckpointStore,
)
from openmed.training.federated.local_trainer import (
    FEDERATED_LOCAL_TRAINER_ERROR_CODES,
    FederatedAdapterTensor,
    FederatedLocalAdapterTrainer,
    FederatedLocalTrainingConfig,
    FederatedLocalTrainingError,
    FederatedLocalTrainingPlan,
    FederatedUpdateTransformContext,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
)
from openmed.training.federated.round_manifest import (
    FederatedRoundManifest,
    FederatedRoundPrivacy,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import (
    SYNTHETIC_ROUND_START,
    synthetic_round_manifest,
    synthetic_update_policy,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

EXAMPLE_MARKER = "placeholder example text"
SEED = 987_654_321_987
POLICY_DIGEST = "sha256:" + "5" * 64
DATASET_DIGEST = "sha256:" + "6" * 64
ACCOUNTANT_IDENTITY = "sha256:" + "7" * 64
INSIDE_WINDOW = SYNTHETIC_ROUND_START + timedelta(minutes=90)
COLLECTING = FederatedRoundLifecycle(state=FederatedRoundState.COLLECTING)
_CLIP = FederatedMechanism.L2_UPDATE_CLIPPING
_NOISE = FederatedMechanism.GAUSSIAN_DP_NOISE


# --- Toy optimizer, cipher, store and accountant ----------------------------


def _example_value(example: object) -> float:
    digest = hashlib.sha256(str(example).encode("utf-8")).digest()
    return int.from_bytes(digest[:2], "big") / 65536


class ToySession:
    """SGD with momentum over a toy objective; state is weights and moments."""

    def __init__(self, backend: ToyBackend, plan: FederatedLocalTrainingPlan):
        self.backend = backend
        self.plan = plan
        self.weights = {
            item.name: [0.0] * item.element_count for item in plan.parameters
        }
        self.moments = {
            item.name: [0.0] * item.element_count for item in plan.parameters
        }
        self.steps = 0

    @property
    def loaded_model_digest(self) -> str:
        return self.plan.model_digest

    @property
    def completed_steps(self) -> int:
        return self.steps + self.backend.step_skew

    def train_step(self, batch: Sequence[object]) -> float:
        if self.backend.crash_at == self.steps + 1:
            raise RuntimeError(f"interrupted at {batch[0]}")
        self.steps += 1
        self.backend.steps_run.append(self.steps)
        rate = self.plan.optimizer.learning_rate
        for position, example in enumerate(batch):
            value = _example_value(example)
            for name, weights in self.weights.items():
                index = (self.steps * 7 + position) % len(weights)
                moments = self.moments[name]
                moments[index] = 0.9 * moments[index] + value
                weights[index] += rate * moments[index]
        return 0.25

    def export_private_state(self) -> bytes:
        return json.dumps(
            {"steps": self.steps, "weights": self.weights, "moments": self.moments}
        ).encode("ascii")

    def restore_private_state(self, state: bytes) -> None:
        self.backend.restored.append(state)
        loaded = json.loads(state)
        self.steps = loaded["steps"]
        self.weights = loaded["weights"]
        self.moments = loaded["moments"]

    def adapter_delta(self) -> Mapping[str, FederatedAdapterTensor]:
        return {
            item.name: FederatedAdapterTensor.from_values(
                item.shape, item.dtype, self.weights[item.name]
            )
            for item in self.plan.parameters
        }

    def close(self) -> None:
        self.backend.closed += 1


class StatelessSession(ToySession):
    export_private_state = None  # type: ignore[assignment]


@dataclass
class ToyBackend:
    backend_kind: FederatedTrainingBackend = FederatedTrainingBackend.TORCH
    crash_at: int | None = None
    step_skew: int = 0
    session_type: type[ToySession] = ToySession
    steps_run: list[int] = field(default_factory=list)
    restored: list[bytes] = field(default_factory=list)
    opened: int = 0
    closed: int = 0

    def open_session(self, plan: FederatedLocalTrainingPlan) -> ToySession:
        self.opened += 1
        return self.session_type(self, plan)


class ToyCipher:
    """Test-only authenticated stream cipher. Never use it for real data."""

    def __init__(self, key: bytes = b"\x01" * 32) -> None:
        self.key = key
        self.sealed: list[bytes] = []

    def _stream(self, nonce: bytes, size: int) -> bytes:
        blocks = (
            hashlib.sha256(self.key + nonce + index.to_bytes(8, "big")).digest()
            for index in range(size // 32 + 1)
        )
        return b"".join(blocks)[:size]

    def seal(self, plaintext: bytes, *, associated_data: bytes) -> bytes:
        self.sealed.append(plaintext)
        nonce = os.urandom(16)
        body = bytes(
            a ^ b for a, b in zip(plaintext, self._stream(nonce, len(plaintext)))
        )
        tag = hmac.new(self.key, nonce + associated_data + body, "sha256").digest()
        return nonce + tag + body

    def open(self, ciphertext: bytes, *, associated_data: bytes) -> bytes:
        nonce, tag, body = ciphertext[:16], ciphertext[16:48], ciphertext[48:]
        expected = hmac.new(self.key, nonce + associated_data + body, "sha256").digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError(f"bad tag {EXAMPLE_MARKER}")
        return bytes(a ^ b for a, b in zip(body, self._stream(nonce, len(body))))


class MemoryStore:
    def __init__(self) -> None:
        self.slots: dict[str, bytes] = {}
        self.saves = 0

    def load(self, slot: str) -> bytes | None:
        return self.slots.get(slot)

    def save(self, slot: str, payload: bytes) -> None:
        self.saves += 1
        self.slots[slot] = payload

    def discard(self, slot: str) -> None:
        self.slots.pop(slot, None)


@dataclass
class ToyAccountant:
    identity: str = ACCOUNTANT_IDENTITY
    refuse: bool = False
    charges: list[tuple[str, int]] = field(default_factory=list)
    contexts: list[FederatedUpdateTransformContext] = field(default_factory=list)

    def charge_release(self, attempt_ref, *, release_index, context):
        if self.refuse:
            raise RuntimeError(EXAMPLE_MARKER)
        if (attempt_ref, release_index) not in self.charges:
            self.charges.append((attempt_ref, release_index))
        self.contexts.append(context)


@dataclass
class RecordingTransform:
    mechanism: FederatedMechanism
    fail: bool = False
    contexts: list[FederatedUpdateTransformContext] = field(default_factory=list)

    def apply(self, delta, *, context):
        self.contexts.append(context)
        if self.fail:
            raise RuntimeError(EXAMPLE_MARKER)
        return delta


# --- Helpers ----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _examples(count: int = 120) -> list[str]:
    return [EXAMPLE_MARKER] + [f"synthetic note {index}" for index in range(1, count)]


def _capabilities(noise: bool = True) -> FederatedClientCapabilities:
    limits = FederatedPrivacyLimits(
        minimum_group_size=10,
        requires_clipping=noise,
        requires_dp_noise=noise,
        max_epsilon=8.0 if noise else None,
        max_delta=1e-5 if noise else None,
    )
    return FederatedClientCapabilities(
        protocol_versions=("v1",),
        mechanisms=tuple(FederatedMechanism),
        training_backends=(FederatedTrainingBackend.TORCH,),
        adapter_formats=(FederatedAdapterFormat.DENSE,),
        resource_class=FederatedResourceClass.SMALL,
        deterministic_kernels=True,
        example_count_band=FederatedExampleCountBand.FROM_100_TO_999,
        privacy_limits=limits,
    )


def _plain_manifest(**changes: Any) -> FederatedRoundManifest:
    values: dict[str, Any] = {
        "update_policy": synthetic_update_policy(require_clipped=False),
        "privacy": FederatedRoundPrivacy(minimum_group_size=10),
    }
    values.update(changes)
    return synthetic_round_manifest(**values)


@dataclass
class Site:
    """One site's persistent pieces across restarts."""

    store: MemoryStore = field(default_factory=MemoryStore)
    cipher: ToyCipher = field(default_factory=ToyCipher)
    accountant: ToyAccountant | None = None

    def checkpointer(self, **changes: Any) -> FederatedTrainingCheckpointer:
        values: dict[str, Any] = {
            "store": self.store,
            "cipher": self.cipher,
            "data_policy_digest": POLICY_DIGEST,
            "dataset_digest": DATASET_DIGEST,
            "accountant": self.accountant,
            "checkpoint_every_steps": 2,
        }
        values.update(changes)
        return FederatedTrainingCheckpointer(**values)


def _trainer(
    backend: ToyBackend,
    *,
    checkpointer: FederatedTrainingCheckpointer | None,
    transforms: Sequence[object] = (),
    **config: Any,
) -> FederatedLocalAdapterTrainer:
    values: dict[str, Any] = {
        "base_model": LocalTrainingAsset("synthetic-base", "synthetic/base-model"),
        "adapter": ParameterEfficientAdapterConfig(
            rank=4, alpha=8, dropout=0.0, target_modules=("query", "value")
        ),
        "max_local_examples": 1_000,
        "max_local_steps": 100,
        "seed": SEED,
    }
    values.update(config)
    return FederatedLocalAdapterTrainer(
        backend=backend,
        config=FederatedLocalTrainingConfig(**values),
        transforms=transforms,
        checkpointer=checkpointer,
    )


def _train(
    trainer: FederatedLocalAdapterTrainer,
    *,
    manifest: FederatedRoundManifest | None = None,
    noise: bool = False,
    examples: list[str] | None = None,
):
    manifest = manifest or _plain_manifest()
    return trainer.train(
        manifest.to_json(),
        expected_manifest_digest=manifest.digest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        lifecycle=COLLECTING,
        now=INSIDE_WINDOW,
        capabilities=_capabilities(noise),
        examples=_examples() if examples is None else examples,
    )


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


def _interrupt(site: Site, crash_at: int = 5, **train: Any) -> ToyBackend:
    backend = ToyBackend(crash_at=crash_at)
    _refusal(
        lambda: _train(_trainer(backend, checkpointer=site.checkpointer()), **train),
        "backend_failed",
    )
    return backend


def _envelope(site: Site) -> tuple[dict[str, Any], bytes]:
    stored = site.store.slots["default"]
    assert stored.startswith(b"OMFLCKP1")
    size = int.from_bytes(stored[8:12], "big")
    return json.loads(stored[12 : 12 + size]), stored[12 + size :]


def _state(site: Site) -> dict[str, Any]:
    header, sealed = _envelope(site)
    raw = site.store.slots["default"]
    size = int.from_bytes(raw[8:12], "big")
    plaintext = site.cipher.open(
        sealed, associated_data=b"OMFLCKP1" + raw[12 : 12 + size]
    )
    body = int.from_bytes(plaintext[:4], "big")
    return json.loads(plaintext[4 : 4 + body])


# --- Resume ---------------------------------------------------------------


def test_interrupted_run_resumes_to_the_uninterrupted_update() -> None:
    baseline = _train(_trainer(ToyBackend(), checkpointer=None))
    site = Site()
    first = _interrupt(site)
    assert first.steps_run == [1, 2, 3, 4]
    assert first.closed == 1
    assert _state(site)["completed_steps"] == 4

    backend = ToyBackend()
    result = _train(_trainer(backend, checkpointer=site.checkpointer()))

    assert result.resumed_from_step == 4
    assert backend.steps_run == [5, 6, 7, 8]
    assert len(backend.restored) == 1
    assert result.update.encode_delta() == baseline.update.encode_delta()
    assert result.update.report == baseline.update.report
    assert result.local_steps == baseline.local_steps == 8
    assert result.release_index == 0


def test_fresh_attempt_checkpoints_on_the_interval_and_before_release() -> None:
    site = Site()
    result = _train(_trainer(ToyBackend(), checkpointer=site.checkpointer()))

    assert result.resumed_from_step is None
    assert site.store.saves == 4  # after steps 2, 4 and 6, then the release
    state = _state(site)
    assert state["phase"] == "release_pending"
    assert state["completed_steps"] == 8
    assert state["release_index"] == 0


def test_checkpoints_hold_digests_and_opaque_state_but_never_examples() -> None:
    site = Site()
    _interrupt(site)
    header, sealed = _envelope(site)

    assert header == {
        "schema_version": FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION,
        "model_digest": _plain_manifest().update_policy.model_digest,
        "round_manifest_digest": _plain_manifest().digest,
        "data_policy_digest": POLICY_DIGEST,
        "dataset_digest": DATASET_DIGEST,
        "optimizer_digest": header["optimizer_digest"],
        "accountant_identity": None,
    }
    state = _state(site)
    assert set(state) == {
        "schema_version",
        "attempt_ref",
        "seed_commitment",
        "phase",
        "completed_steps",
        "release_index",
    }
    marker = EXAMPLE_MARKER.encode("utf-8")
    assert marker not in site.store.slots["default"]
    assert all(marker not in plaintext for plaintext in site.cipher.sealed)
    assert all(str(SEED).encode() not in plaintext for plaintext in site.cipher.sealed)
    assert b"moments" not in site.store.slots["default"]


def test_private_state_never_enters_the_outbound_update() -> None:
    site = Site()
    _interrupt(site)
    result = _train(_trainer(ToyBackend(), checkpointer=site.checkpointer()))

    outbound = result.update.report.to_json()
    payload = result.update.encode_delta()
    for text in (outbound, repr(result)):
        assert "attempt" not in text
        assert "moments" not in text
        assert "checkpoint" not in text
    assert b"moments" not in payload
    assert _state(site)["attempt_ref"] not in outbound + repr(result)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (
            {
                "manifest": _plain_manifest(
                    update_policy=synthetic_update_policy(
                        model_digest="sha256:" + "e" * 64, require_clipped=False
                    )
                )
            },
            "checkpoint_model_mismatch",
        ),
        (
            {"manifest": _plain_manifest(expected_metrics=("direct_id_recall",))},
            "checkpoint_round_mismatch",
        ),
        (
            {"checkpointer": {"data_policy_digest": "sha256:" + "8" * 64}},
            "checkpoint_policy_mismatch",
        ),
        (
            {"checkpointer": {"dataset_digest": "sha256:" + "9" * 64}},
            "checkpoint_dataset_mismatch",
        ),
        (
            {
                "config": {
                    "adapter": ParameterEfficientAdapterConfig(
                        rank=8, alpha=8, dropout=0.0, target_modules=("query", "value")
                    )
                }
            },
            "checkpoint_optimizer_mismatch",
        ),
        ({"examples": _examples(121)}, "checkpoint_optimizer_mismatch"),
        (
            {"checkpointer": {"accountant": ToyAccountant()}},
            "checkpoint_accountant_mismatch",
        ),
        ({"config": {"seed": SEED + 1}}, "checkpoint_seed_mismatch"),
        (
            {"checkpointer": {"cipher": ToyCipher(b"\x02" * 32)}},
            "checkpoint_unreadable",
        ),
    ],
)
def test_incompatible_attempts_are_refused_before_any_session(change, code) -> None:
    site = Site()
    _interrupt(site)
    stored = site.store.slots["default"]
    backend = ToyBackend()
    checkpointer = site.checkpointer(**change.get("checkpointer", {}))
    trainer = _trainer(backend, checkpointer=checkpointer, **change.get("config", {}))

    _refusal(
        lambda: _train(
            trainer, manifest=change.get("manifest"), examples=change.get("examples")
        ),
        code,
    )
    assert backend.opened == 0
    assert site.store.slots["default"] == stored


@pytest.mark.parametrize(
    "tamper",
    [
        lambda raw: raw[:-1] + bytes([raw[-1] ^ 1]),
        lambda raw: raw[:20],
        lambda raw: b"NOTACKPT" + raw[8:],
        lambda raw: raw[:8] + (1 << 30).to_bytes(4, "big") + raw[12:],
        lambda raw: raw.replace(b'"schema_version"', b'"schema_versioN"', 1),
    ],
)
def test_damaged_checkpoints_are_unreadable(tamper) -> None:
    site = Site()
    _interrupt(site)
    site.store.slots["default"] = tamper(site.store.slots["default"])
    backend = ToyBackend()
    _refusal(
        lambda: _train(_trainer(backend, checkpointer=site.checkpointer())),
        "checkpoint_unreadable",
    )
    assert backend.opened == 0


def test_discarding_the_checkpoint_starts_a_fresh_attempt() -> None:
    site = Site()
    _interrupt(site)
    site.checkpointer().discard()
    backend = ToyBackend()
    result = _train(_trainer(backend, checkpointer=site.checkpointer()))
    assert result.resumed_from_step is None
    assert backend.steps_run == list(range(1, 9))


def test_sessions_must_be_resumable_and_reconcile_their_steps() -> None:
    _refusal(
        lambda: _train(
            _trainer(
                ToyBackend(session_type=StatelessSession),
                checkpointer=Site().checkpointer(),
            )
        ),
        "backend_not_resumable",
    )
    _refusal(
        lambda: _train(
            _trainer(ToyBackend(step_skew=1), checkpointer=Site().checkpointer())
        ),
        "checkpoint_step_mismatch",
    )
    site = Site()
    _interrupt(site)
    backend = ToyBackend(step_skew=-1)
    _refusal(
        lambda: _train(_trainer(backend, checkpointer=site.checkpointer())),
        "checkpoint_step_mismatch",
    )
    assert backend.steps_run == []


# --- Privacy expenditure ----------------------------------------------------


def test_noised_round_requires_an_accountant() -> None:
    backend = ToyBackend()
    _refusal(
        lambda: _train(
            _trainer(
                backend,
                checkpointer=Site().checkpointer(),
                transforms=(RecordingTransform(_CLIP), RecordingTransform(_NOISE)),
            ),
            manifest=synthetic_round_manifest(),
            noise=True,
        ),
        "missing_privacy_accountant",
    )
    assert backend.opened == 0


def test_noise_added_after_release_still_needs_an_accountant() -> None:
    # Distributed noise is added after the trainer releases the update, but a
    # re-release is still a new noised release, so it is accounted the same.
    backend = ToyBackend()
    trainer = FederatedLocalAdapterTrainer(
        backend=backend,
        config=FederatedLocalTrainingConfig(
            base_model=LocalTrainingAsset("synthetic-base", "synthetic/base-model"),
            adapter=ParameterEfficientAdapterConfig(
                rank=4, alpha=8, dropout=0.0, target_modules=("query", "value")
            ),
            max_local_examples=1_000,
            max_local_steps=100,
            seed=SEED,
        ),
        transforms=(RecordingTransform(_CLIP),),
        checkpointer=Site().checkpointer(),
        noise_placement="distributed",
    )
    _refusal(
        lambda: _train(trainer, manifest=synthetic_round_manifest(), noise=True),
        "missing_privacy_accountant",
    )
    assert backend.opened == 0


def _noised_run(
    site: Site, backend: ToyBackend, noise: RecordingTransform, **changes: Any
):
    return _train(
        _trainer(
            backend,
            checkpointer=site.checkpointer(**changes),
            transforms=(RecordingTransform(_CLIP), noise),
        ),
        manifest=synthetic_round_manifest(),
        noise=True,
    )


def test_release_is_charged_before_noise_and_checkpointed_as_pending() -> None:
    site = Site(accountant=ToyAccountant())
    noise = RecordingTransform(_NOISE)
    result = _noised_run(site, ToyBackend(), noise)

    attempt_ref = _state(site)["attempt_ref"]
    assert site.accountant.charges == [(attempt_ref, 0)]
    assert [context.release_index for context in noise.contexts] == [0]
    assert result.release_index == 0
    assert _envelope(site)[0]["accountant_identity"] == ACCOUNTANT_IDENTITY


def test_unknown_expenditure_aborts_by_default() -> None:
    site = Site(accountant=ToyAccountant())
    _refusal(
        lambda: _noised_run(site, ToyBackend(), RecordingTransform(_NOISE, fail=True)),
        "update_transform_failed",
    )
    assert _state(site)["phase"] == "release_pending"
    backend = ToyBackend()
    _refusal(
        lambda: _noised_run(site, backend, RecordingTransform(_NOISE)),
        "privacy_expenditure_unknown",
    )
    assert backend.opened == 0


def test_unknown_expenditure_can_be_accounted_conservatively() -> None:
    site = Site(accountant=ToyAccountant())
    first_noise = RecordingTransform(_NOISE, fail=True)
    _refusal(
        lambda: _noised_run(site, ToyBackend(), first_noise), "update_transform_failed"
    )
    attempt_ref = _state(site)["attempt_ref"]

    backend = ToyBackend()
    noise = RecordingTransform(_NOISE)
    result = _noised_run(
        site,
        backend,
        noise,
        unknown_expenditure=FederatedUnknownExpenditurePolicy.ACCOUNT_CONSERVATIVELY,
    )

    assert backend.steps_run == []
    assert result.resumed_from_step == 8
    assert result.release_index == 1
    assert site.accountant.charges == [(attempt_ref, 0), (attempt_ref, 1)]
    assert [context.release_index for context in first_noise.contexts] == [0]
    assert [context.release_index for context in noise.contexts] == [1]
    assert _state(site)["release_index"] == 1


def test_refused_charge_stops_before_noise_and_is_recharged_on_resume() -> None:
    site = Site(accountant=ToyAccountant(refuse=True))
    noise = RecordingTransform(_NOISE)
    _refusal(lambda: _noised_run(site, ToyBackend(), noise), "privacy_charge_refused")
    assert noise.contexts == []
    assert _state(site)["release_index"] == 0

    site.accountant.refuse = False
    attempt_ref = _state(site)["attempt_ref"]
    _noised_run(
        site,
        ToyBackend(),
        RecordingTransform(_NOISE),
        unknown_expenditure=FederatedUnknownExpenditurePolicy.ACCOUNT_CONSERVATIVELY,
    )
    assert site.accountant.charges == [(attempt_ref, 0), (attempt_ref, 1)]


def test_noiseless_round_re_releases_the_same_update() -> None:
    site = Site()
    first = _train(_trainer(ToyBackend(), checkpointer=site.checkpointer()))
    backend = ToyBackend()
    second = _train(_trainer(backend, checkpointer=site.checkpointer()))

    assert backend.steps_run == []
    assert second.release_index == 1
    assert second.update.encode_delta() == first.update.encode_delta()


# --- Configuration, cipher and store -----------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"store": object()},
        {"cipher": object()},
        {"accountant": object()},
        {"data_policy_digest": "not-a-digest"},
        {"dataset_digest": None},
        {"slot": "Bad Slot"},
        {"checkpoint_every_steps": 0},
        {"unknown_expenditure": "abort"},
    ],
)
def test_invalid_checkpointer_settings_are_refused(changes) -> None:
    _refusal(lambda: Site().checkpointer(**changes), "invalid_checkpointer")


def test_trainer_requires_a_real_checkpointer() -> None:
    _refusal(
        lambda: _trainer(ToyBackend(), checkpointer=object()), "invalid_checkpointer"
    )


def test_checkpointer_warns_once_as_experimental() -> None:
    with pytest.warns(OpenMedExperimentalWarning, match="private_learning"):
        Site().checkpointer()
    assert "store" not in repr(Site().checkpointer())


def test_aes_gcm_cipher_authenticates_and_hides_its_key() -> None:
    pytest.importorskip("cryptography")
    key = bytes(range(32))
    cipher = AesGcmCheckpointCipher(key)
    sealed = cipher.seal(b"opaque state", associated_data=b"header")

    assert cipher.open(sealed, associated_data=b"header") == b"opaque state"
    assert sealed != cipher.seal(b"opaque state", associated_data=b"header")
    assert b"opaque state" not in sealed
    for call in (
        lambda: cipher.open(sealed, associated_data=b"other"),
        lambda: AesGcmCheckpointCipher(bytes(32)).open(
            sealed, associated_data=b"header"
        ),
        lambda: cipher.open(
            sealed[:-1] + bytes([sealed[-1] ^ 1]), associated_data=b"header"
        ),
        lambda: cipher.open(b"short", associated_data=b"header"),
    ):
        with pytest.raises(ValueError):
            call()
    assert key.hex() not in repr(cipher)
    for bad in (b"short", "0" * 32, bytes(20)):
        with pytest.raises(ValueError):
            AesGcmCheckpointCipher(bad)


def test_resume_works_end_to_end_with_aes_gcm_and_a_directory(tmp_path: Path) -> None:
    pytest.importorskip("cryptography")
    store = LocalDirectoryCheckpointStore(tmp_path / "checkpoints")
    cipher = AesGcmCheckpointCipher(bytes(range(32)))

    def checkpointer() -> FederatedTrainingCheckpointer:
        return FederatedTrainingCheckpointer(
            store=store,
            cipher=cipher,
            data_policy_digest=POLICY_DIGEST,
            dataset_digest=DATASET_DIGEST,
            checkpoint_every_steps=3,
        )

    baseline = _train(_trainer(ToyBackend(), checkpointer=None))
    _refusal(
        lambda: _train(_trainer(ToyBackend(crash_at=7), checkpointer=checkpointer())),
        "backend_failed",
    )
    result = _train(_trainer(ToyBackend(), checkpointer=checkpointer()))

    assert result.resumed_from_step == 6
    assert result.update.encode_delta() == baseline.update.encode_delta()
    files = sorted(path.name for path in (tmp_path / "checkpoints").iterdir())
    assert files == ["default.ckpt"]
    assert (
        EXAMPLE_MARKER.encode()
        not in (tmp_path / "checkpoints" / "default.ckpt").read_bytes()
    )


def test_directory_store_is_atomic_owner_only_and_slot_checked(tmp_path: Path) -> None:
    store = LocalDirectoryCheckpointStore(tmp_path / "store")
    assert store.load("default") is None
    store.save("default", b"one")
    store.save("default", b"two")

    path = tmp_path / "store" / "default.ckpt"
    assert store.load("default") == b"two"
    if os.name == "posix":  # Windows has no owner-only POSIX mode bits
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert sorted(item.name for item in path.parent.iterdir()) == ["default.ckpt"]
    store.discard("default")
    store.discard("default")
    assert store.load("default") is None
    for slot in ("../escape", "", "UPPER", "a" * 65):
        with pytest.raises(ValueError):
            store.save(slot, b"x")
    with pytest.raises(TypeError):
        store.save("default", "text")
    assert str(tmp_path) not in repr(store)


def test_store_failures_are_value_free() -> None:
    class BrokenStore(MemoryStore):
        def save(self, slot: str, payload: bytes) -> None:
            raise OSError(EXAMPLE_MARKER)

    site = Site(store=BrokenStore())
    _refusal(
        lambda: _train(_trainer(ToyBackend(), checkpointer=site.checkpointer())),
        "checkpoint_store_failed",
    )
