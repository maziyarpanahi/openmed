"""Offline tests for transactional federated adapter materialization.

Adapters are tiny synthetic tensors in a JSON test encoding, decisions are
protocol-shaped fakes naming the canonical candidate digest, and every other
digest is a placeholder. One test runs the real trainer encodings.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import socket
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated import adapter_materializer as materializer_module
from openmed.training.federated.adapter_materializer import (
    FEDERATED_MATERIALIZATION_ERROR_CODES,
    FederatedAdapterMaterializationError,
    FederatedAdapterMaterializer,
    FederatedMaterializationOutcome,
    FederatedModelGeneration,
)
from openmed.training.federated.candidate_digest import (
    CANDIDATE_ADAPTER_FILENAME,
    adapter_candidate_digest,
    candidate_digest,
)
from openmed.training.federated.update_allowlist import FederatedDenseTensor
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import (
    SYNTHETIC_MODEL_DIGEST,
    synthetic_round_manifest,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

EXAMPLE_MARKER = "placeholder example text"
MANIFEST = synthetic_round_manifest()
DECISION_ID = "sha256:" + "d" * 64


class Outcome(str, Enum):
    """Mirrors the promotion outcome enum: a str subclass without __str__."""

    PROMOTE = "promote"
    HOLD = "hold"
    REJECT = "reject"


@dataclass(frozen=True)
class Decision:
    candidate_digest: str
    outcome: object = Outcome.PROMOTE
    decision_id: str = DECISION_ID
    reason_codes: tuple[str, ...] = ()


def _digest(payload: bytes) -> str:
    return adapter_candidate_digest(payload)


def _adapter(scale: float = 1.0, **overrides: Any) -> bytes:
    tensors: dict[str, Any] = {
        item.name: {
            "shape": list(item.shape),
            "dtype": item.dtype,
            "values": [scale * index / 100 for index in range(item.element_count)],
        }
        for item in MANIFEST.update_policy.parameters
    }
    tensors.update(overrides)
    tensors = {name: value for name, value in tensors.items() if value is not None}
    return json.dumps(tensors, sort_keys=True).encode("utf-8")


def json_reader(payload: bytes, *, parameters):
    decoded = json.loads(payload)
    return {
        name: FederatedDenseTensor(
            tuple(item["shape"]), item["dtype"], tuple(item["values"])
        )
        for name, item in decoded.items()
    }


@dataclass
class RecordingCheck:
    result: Sequence[str] = ()
    fail: bool = False
    egress: bool = False
    seen: list[FederatedModelGeneration] = field(default_factory=list)
    adapters: list[bytes] = field(default_factory=list)

    def __call__(self, generation: FederatedModelGeneration):
        self.seen.append(generation)
        self.adapters.append(generation.adapter_path.read_bytes())
        if self.fail:
            raise RuntimeError(EXAMPLE_MARKER)
        if self.egress:
            socket.create_connection(("192.0.2.1", 9), timeout=0.01)
        return self.result


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _materializer(root: Path, **changes: Any) -> FederatedAdapterMaterializer:
    values: dict[str, Any] = {
        "root": root,
        "base_model_digest": SYNTHETIC_MODEL_DIGEST,
        "reader": json_reader,
    }
    values.update(changes)
    return FederatedAdapterMaterializer(**values)


def _apply(materializer: FederatedAdapterMaterializer, payload: bytes, **changes):
    decision = changes.pop("decision", Decision(_digest(payload)))
    return materializer.apply(
        payload, manifest=changes.pop("manifest", MANIFEST), decision=decision
    )


def _refusal(call, code: str) -> FederatedAdapterMaterializationError:
    with pytest.raises(FederatedAdapterMaterializationError) as caught:
        call()
    error = caught.value
    assert error.code == code
    assert error.code in FEDERATED_MATERIALIZATION_ERROR_CODES
    assert error.__cause__ is None
    assert error.__context__ is None
    assert EXAMPLE_MARKER not in str(error)
    return error


def _tree(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != ".lock"
    )


def _generation_dirs(root: Path) -> list[str]:
    generations = root / "generations"
    return (
        sorted(path.name for path in generations.iterdir())
        if generations.exists()
        else []
    )


# --- Applying and activating -----------------------------------------------


def test_accepted_adapter_becomes_the_active_generation(tmp_path: Path) -> None:
    check = RecordingCheck()
    materializer = _materializer(tmp_path, checks=(check, RecordingCheck()))
    payload = _adapter()
    receipt = _apply(materializer, payload)

    assert receipt.outcome is FederatedMaterializationOutcome.ACTIVATED
    assert receipt.previous_generation_id is None
    assert receipt.checks_passed == 2
    assert receipt.candidate_digest == _digest(payload)
    assert receipt.decision_id == DECISION_ID
    assert receipt.round_manifest_digest == MANIFEST.digest
    assert receipt.base_model_digest == SYNTHETIC_MODEL_DIGEST

    active = materializer.active_generation()
    assert active.generation_id == receipt.generation_id
    assert active.adapter_path.read_bytes() == payload
    assert check.adapters == [payload]
    assert check.seen[0].generation_id == receipt.generation_id
    assert _tree(tmp_path) == [
        "ACTIVE",
        f"generations/{receipt.generation_id}/adapter_model.safetensors",
        f"generations/{receipt.generation_id}/generation.json",
    ]
    record = json.loads(
        (
            tmp_path / "generations" / receipt.generation_id / "generation.json"
        ).read_text()
    )
    assert record == active.to_dict()
    assert record["clinically_qualified"] is False


def test_receipts_and_records_are_value_free(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    receipt = _apply(materializer, _adapter())
    payload = receipt.to_dict()

    assert set(payload) == {
        "schema_version",
        "outcome",
        "generation_id",
        "previous_generation_id",
        "candidate_digest",
        "decision_id",
        "base_model_digest",
        "round_manifest_digest",
        "checks_passed",
        "clinically_qualified",
        "uploaded",
    }
    assert payload["clinically_qualified"] is False
    assert payload["uploaded"] is False
    texts = (
        receipt.to_json(),
        repr(receipt),
        repr(materializer),
        repr(materializer.active_generation()),
        json.dumps(materializer.active_generation().to_dict()),
        (tmp_path / "ACTIVE").read_text(),
    )
    forbidden = {case.field for case in FORBIDDEN_FIELD_CASES}
    assert not forbidden & set(payload)
    for text in texts:
        assert str(tmp_path) not in text
        assert "0.01" not in text
        for case in FORBIDDEN_FIELD_CASES:
            if case.marker is not None:
                assert case.marker not in text


def test_reapplying_the_same_adapter_is_idempotent(tmp_path: Path) -> None:
    check = RecordingCheck()
    materializer = _materializer(tmp_path, checks=(check,))
    payload = _adapter()
    first = _apply(materializer, payload)
    before = {
        path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()
    }
    again = _apply(materializer, payload, decision=Decision(_digest(payload)))

    assert again.outcome is FederatedMaterializationOutcome.ALREADY_ACTIVE
    assert again.generation_id == first.generation_id
    assert again.checks_passed == 0
    assert len(check.seen) == 1
    after = {
        path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()
    }
    assert after == before


def test_new_adapter_keeps_the_previous_generation_for_rollback(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    first = _apply(materializer, _adapter(1.0))
    second = _apply(materializer, _adapter(2.0))

    assert second.outcome is FederatedMaterializationOutcome.ACTIVATED
    assert second.previous_generation_id == first.generation_id
    assert _generation_dirs(tmp_path) == sorted(
        [first.generation_id, second.generation_id]
    )

    rolled = materializer.rollback()
    assert rolled.outcome is FederatedMaterializationOutcome.ROLLED_BACK
    assert rolled.generation_id == first.generation_id
    assert rolled.previous_generation_id == second.generation_id
    assert materializer.active_generation().adapter_path.read_bytes() == _adapter(1.0)
    assert materializer.rollback().generation_id == second.generation_id


def test_rollback_and_lookup_need_generations(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    _refusal(materializer.active_generation, "no_active_generation")
    _refusal(materializer.rollback, "no_active_generation")
    _apply(materializer, _adapter())
    _refusal(materializer.rollback, "no_previous_generation")


# --- Refusals leave the previous model usable -------------------------------


def _quarantine(**overrides: Any) -> bytes:
    return _adapter(3.0, **overrides)


_WRONG_SHAPE = {"shape": [16, 4], "dtype": "float32", "values": [0.0] * 64}
_WRONG_DTYPE = {"shape": [4, 16], "dtype": "float64", "values": [0.0] * 64}
_NON_FINITE = {"shape": [4, 16], "dtype": "float32", "values": [float("nan")] * 64}
_BASE_TENSOR = {"shape": [2], "dtype": "float32", "values": [0.0, 0.0]}


@pytest.mark.parametrize(
    ("payload", "reasons"),
    [
        (_quarantine(**{"adapter.lora_A.weight": _WRONG_SHAPE}), ("shape_mismatch",)),
        (_quarantine(**{"adapter.lora_A.weight": _WRONG_DTYPE}), ("dtype_mismatch",)),
        (
            _quarantine(**{"adapter.lora_A.weight": _NON_FINITE}),
            ("non_finite_values",),
        ),
        (
            _quarantine(**{"base.encoder.weight": _BASE_TENSOR}),
            ("unexpected_parameter",),
        ),
        (_quarantine(**{"adapter.lora_B.weight": None}), ("missing_parameter",)),
    ],
)
def test_tensor_mismatches_are_quarantined_before_any_write(
    tmp_path: Path, payload: bytes, reasons: tuple[str, ...]
) -> None:
    materializer = _materializer(tmp_path)
    accepted = _apply(materializer, _adapter())
    before = _tree(tmp_path)

    error = _refusal(lambda: _apply(materializer, payload), "adapter_quarantined")
    assert error.reasons == reasons
    assert _tree(tmp_path) == before
    assert materializer.active_generation().generation_id == accepted.generation_id


@pytest.mark.parametrize(
    ("decision", "code"),
    [
        (
            Decision(_digest(_adapter(2.0)), outcome=Outcome.HOLD),
            "decision_not_promoted",
        ),
        (Decision(_digest(_adapter(2.0)), outcome="reject"), "decision_not_promoted"),
        (Decision(_digest(_adapter(9.0))), "candidate_digest_mismatch"),
        (Decision("not-a-digest"), "invalid_decision"),
        (
            Decision(_digest(_adapter(2.0)), decision_id="sha256:short"),
            "invalid_decision",
        ),
        (Decision(_digest(_adapter(2.0)), outcome=1), "invalid_decision"),
        (object(), "invalid_decision"),
    ],
)
def test_only_a_matching_promote_decision_activates(
    tmp_path: Path, decision: object, code: str
) -> None:
    materializer = _materializer(tmp_path)
    accepted = _apply(materializer, _adapter())
    before = _tree(tmp_path)

    _refusal(lambda: _apply(materializer, _adapter(2.0), decision=decision), code)
    assert _tree(tmp_path) == before
    assert materializer.active_generation().generation_id == accepted.generation_id


def test_stale_approval_cannot_activate_different_bytes(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    approved = _adapter(1.0)
    _apply(materializer, approved)
    stale = Decision(_digest(approved))
    _refusal(
        lambda: _apply(materializer, _adapter(2.0), decision=stale),
        "candidate_digest_mismatch",
    )


def test_the_staged_candidate_has_the_canonical_digest(tmp_path: Path) -> None:
    from openmed.core.hf_publish import private_learning_candidate_digest

    payload = _adapter()
    receipt = _apply(_materializer(tmp_path / "site"), payload)
    staged = _materializer(tmp_path / "site").active_generation().adapter_path

    assert staged.name == CANDIDATE_ADAPTER_FILENAME
    assert receipt.candidate_digest == candidate_digest(staged)
    # A published checkpoint holding the same adapter, with its card and
    # provenance, names the same candidate, so one decision covers both.
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / CANDIDATE_ADAPTER_FILENAME).write_bytes(payload)
    (checkpoint / "README.md").write_text("synthetic card")
    (checkpoint / "training_provenance.json").write_text("{}")
    assert private_learning_candidate_digest(checkpoint) == receipt.candidate_digest


def test_a_plain_sha256_of_the_bytes_is_not_the_candidate_digest(
    tmp_path: Path,
) -> None:
    payload = _adapter()
    plain = Decision("sha256:" + hashlib.sha256(payload).hexdigest())
    _refusal(
        lambda: _apply(_materializer(tmp_path), payload, decision=plain),
        "candidate_digest_mismatch",
    )
    assert not (tmp_path / "generations").exists()


def test_an_update_encoded_aggregate_is_staged_as_its_safetensors_file(
    tmp_path: Path,
) -> None:
    from openmed.training.federated.local_trainer import (
        FederatedAdapterTensor,
        decode_adapter_delta,
        decode_adapter_update,
        encode_adapter_delta,
        encode_adapter_update,
    )

    parameters = MANIFEST.update_policy.parameters
    aggregate = {
        item.name: FederatedAdapterTensor.from_values(
            item.shape,
            item.dtype,
            [index / 64 for index in range(item.element_count)],
        )
        for item in parameters
    }
    received = encode_adapter_update(aggregate)
    adapter_file = encode_adapter_delta(
        decode_adapter_update(received, parameters=parameters)
    )
    materializer = _materializer(tmp_path, reader=decode_adapter_delta)

    receipt = _apply(materializer, adapter_file)
    active = materializer.active_generation()
    assert active.adapter_path.read_bytes() == adapter_file
    assert receipt.candidate_digest == adapter_candidate_digest(adapter_file)
    # The update bytes are not a safetensors file and never stage.
    _refusal(
        lambda: _apply(
            _materializer(tmp_path / "raw", reader=decode_adapter_delta), received
        ),
        "adapter_unreadable",
    )


def test_wrong_base_model_is_refused(tmp_path: Path) -> None:
    accepted = _apply(_materializer(tmp_path), _adapter())
    other_base = _materializer(tmp_path, base_model_digest="sha256:" + "e" * 64)
    _refusal(lambda: _apply(other_base, _adapter(2.0)), "base_model_mismatch")
    assert (
        _materializer(tmp_path).active_generation().generation_id
        == accepted.generation_id
    )


def test_reader_failures_and_bad_requests_are_value_free(tmp_path: Path) -> None:
    def broken_reader(payload, *, parameters):
        raise ValueError(EXAMPLE_MARKER)

    _refusal(
        lambda: _apply(_materializer(tmp_path, reader=broken_reader), _adapter()),
        "adapter_unreadable",
    )
    _refusal(
        lambda: _apply(
            _materializer(tmp_path, reader=lambda payload, *, parameters: [1]),
            _adapter(),
        ),
        "adapter_unreadable",
    )
    materializer = _materializer(tmp_path)
    _refusal(
        lambda: materializer.apply(
            "text", manifest=MANIFEST, decision=Decision(DECISION_ID)
        ),
        "invalid_request",
    )
    _refusal(
        lambda: materializer.apply(
            _adapter(), manifest=MANIFEST.to_dict(), decision=Decision(DECISION_ID)
        ),
        "invalid_request",
    )


# --- Partial writes and interrupted activation ------------------------------


def test_partial_write_leaves_the_previous_generation_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    materializer = _materializer(tmp_path)
    accepted = _apply(materializer, _adapter())
    original = materializer_module._write_durable

    def half_write(path: Path, payload: bytes) -> None:
        if path.name == "adapter_model.safetensors":
            path.write_bytes(payload[: len(payload) // 2])
            raise OSError(f"disk full at {path}")
        original(path, payload)

    monkeypatch.setattr(materializer_module, "_write_durable", half_write)
    error = _refusal(
        lambda: _apply(materializer, _adapter(2.0)), "generation_write_failed"
    )
    assert str(tmp_path) not in str(error)
    assert _generation_dirs(tmp_path) == [accepted.generation_id]
    assert list((tmp_path / ".staging").iterdir()) == []
    assert materializer.active_generation().generation_id == accepted.generation_id

    monkeypatch.setattr(materializer_module, "_write_durable", original)
    assert _apply(materializer, _adapter(2.0)).previous_generation_id == (
        accepted.generation_id
    )


def test_leftover_staging_from_a_crash_is_swept(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    _apply(materializer, _adapter())
    leftover = tmp_path / ".staging" / "crashed"
    leftover.mkdir(parents=True)
    (leftover / "adapter_model.safetensors").write_bytes(b"partial")
    (tmp_path / ".ACTIVE.deadbeef.tmp").write_bytes(b"partial")

    _apply(materializer, _adapter(2.0))
    assert list((tmp_path / ".staging").iterdir()) == []
    assert not (tmp_path / ".ACTIVE.deadbeef.tmp").exists()


def test_interrupted_activation_keeps_the_previous_model_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = RecordingCheck()
    materializer = _materializer(tmp_path, checks=(check,))
    accepted = _apply(materializer, _adapter())
    original = os.replace

    def interrupted(source, destination):
        if Path(destination).name == "ACTIVE":
            raise OSError("power lost")
        original(source, destination)

    monkeypatch.setattr(materializer_module.os, "replace", interrupted)
    _refusal(lambda: _apply(materializer, _adapter(2.0)), "activation_failed")
    monkeypatch.setattr(materializer_module.os, "replace", original)

    assert materializer.active_generation().generation_id == accepted.generation_id
    assert len(_generation_dirs(tmp_path)) == 2
    assert not list(tmp_path.glob(".ACTIVE.*.tmp"))

    resumed = _apply(materializer, _adapter(2.0))
    assert resumed.outcome is FederatedMaterializationOutcome.ACTIVATED
    assert resumed.previous_generation_id == accepted.generation_id
    assert len(check.seen) == 3  # first apply, interrupted apply, resumed apply


def test_damaged_inactive_generation_is_rebuilt(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    _apply(materializer, _adapter(1.0))
    second = _apply(materializer, _adapter(2.0))
    materializer.rollback()
    adapter = (
        tmp_path / "generations" / second.generation_id / "adapter_model.safetensors"
    )
    adapter.write_bytes(b"tampered")

    receipt = _apply(materializer, _adapter(2.0))
    assert receipt.generation_id == second.generation_id
    assert materializer.active_generation().adapter_path.read_bytes() == _adapter(2.0)


def test_damaged_active_generation_is_detected_and_repaired(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    first = _apply(materializer, _adapter(1.0))
    second = _apply(materializer, _adapter(2.0))
    adapter = (
        tmp_path / "generations" / second.generation_id / "adapter_model.safetensors"
    )
    adapter.write_bytes(b"tampered")

    _refusal(materializer.active_generation, "generation_corrupt")
    repaired = _apply(materializer, _adapter(2.0))
    assert repaired.outcome is FederatedMaterializationOutcome.ACTIVATED
    assert repaired.previous_generation_id == first.generation_id
    assert materializer.active_generation().generation_id == second.generation_id


@pytest.mark.parametrize(
    "pointer",
    [b"garbage", b'{"schema_version": "x"}', b"\xff\xfe"],
)
def test_damaged_active_pointer_fails_closed(tmp_path: Path, pointer: bytes) -> None:
    materializer = _materializer(tmp_path)
    _apply(materializer, _adapter())
    (tmp_path / "ACTIVE").write_bytes(pointer)
    _refusal(materializer.active_generation, "generation_corrupt")
    _refusal(lambda: _apply(materializer, _adapter(2.0)), "generation_corrupt")


def test_generation_record_tampering_is_detected(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    receipt = _apply(materializer, _adapter())
    record_path = tmp_path / "generations" / receipt.generation_id / "generation.json"
    record = json.loads(record_path.read_text())
    record["clinically_qualified"] = True
    record_path.write_text(json.dumps(record))
    _refusal(materializer.active_generation, "generation_corrupt")


# --- Local checks -------------------------------------------------------------


def test_failing_check_keeps_the_previous_generation(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    accepted = _apply(materializer, _adapter())
    failing = _materializer(
        tmp_path, checks=(RecordingCheck(result=["smoke_recall_drop", "load_failed"]),)
    )

    error = _refusal(lambda: _apply(failing, _adapter(2.0)), "local_check_failed")
    assert error.reasons == ("load_failed", "smoke_recall_drop")
    assert _generation_dirs(tmp_path) == [accepted.generation_id]
    assert materializer.active_generation().generation_id == accepted.generation_id


def test_failing_check_never_removes_the_rollback_target(tmp_path: Path) -> None:
    materializer = _materializer(tmp_path)
    first = _apply(materializer, _adapter(1.0))
    _apply(materializer, _adapter(2.0))
    failing = _materializer(tmp_path, checks=(RecordingCheck(result=["load_failed"]),))

    _refusal(lambda: _apply(failing, _adapter(1.0)), "local_check_failed")
    assert first.generation_id in _generation_dirs(tmp_path)
    assert materializer.rollback().generation_id == first.generation_id


@pytest.mark.parametrize(
    ("check", "code"),
    [
        (RecordingCheck(fail=True), "local_check_error"),
        (RecordingCheck(result="load_failed"), "local_check_error"),
        (RecordingCheck(result=["Not A Code"]), "local_check_error"),
        (RecordingCheck(result=[EXAMPLE_MARKER]), "local_check_error"),
        (RecordingCheck(egress=True), "network_egress_attempted"),
    ],
)
def test_check_errors_are_value_free(tmp_path: Path, check, code) -> None:
    original = (socket.socket, socket.create_connection)
    materializer = _materializer(tmp_path, checks=(check,))
    _refusal(lambda: _apply(materializer, _adapter()), code)
    assert (socket.socket, socket.create_connection) == original
    _refusal(materializer.active_generation, "no_active_generation")


# --- Configuration and errors -----------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"base_model_digest": "sha256:short"},
        {"reader": None},
        {"checks": RecordingCheck()},
        {"checks": (object(),)},
        {"network_guard": "off"},
    ],
)
def test_invalid_materializer_settings_are_refused(tmp_path: Path, changes) -> None:
    _refusal(lambda: _materializer(tmp_path, **changes), "invalid_materializer")


def test_materializer_warns_once_as_experimental(tmp_path: Path) -> None:
    with pytest.warns(OpenMedExperimentalWarning, match="private_learning"):
        _materializer(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", OpenMedExperimentalWarning)
        _materializer(tmp_path)


def test_materialization_error_is_rooted_and_pickles_its_reasons() -> None:
    error = FederatedAdapterMaterializationError(
        "local_check_failed", "a required local check failed", reasons=["load_failed"]
    )
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "local_check_failed"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored), restored.reasons) == (
        error.code,
        str(error),
        error.reasons,
    )
