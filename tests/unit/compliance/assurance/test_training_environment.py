"""Tests for signed private-training environment locks."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from openmed.compliance.assurance import training_environment as module
from openmed.compliance.assurance.training_environment import (
    DEFAULT_PINNED_PACKAGES,
    TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION,
    EnvironmentDecision,
    EnvironmentReason,
    HmacEnvironmentLockKey,
    TrainingEnvironmentDisallowedError,
    TrainingEnvironmentLock,
    TrainingEnvironmentLockError,
    TrainingEnvironmentPolicy,
    TrainingEnvironmentSignature,
    TrainingEnvironmentSignatureVerifier,
    TrainingEnvironmentSigner,
    build_training_environment_lock,
    capture_training_environment,
    compute_tokenizer_digest,
    verify_training_environment,
)
from openmed.compliance.reproducible_release import compute_dependency_lock_digest
from openmed.core.errors import OpenMedError
from openmed.core.repro_hash import compute_reproducibility_hash
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

_MODEL = "sha256:" + "a" * 64
_ADAPTER = "sha256:" + "b" * 64
_TOKENIZER = "sha256:" + "c" * 64
_DEP_LOCK = "sha256:" + "d" * 64
_OTHER = "sha256:" + "e" * 64
_KEY = HmacEnvironmentLockKey(
    "coordinator-2026-11", b"synthetic-test-key-material-0001"
)
_OTHER_KEY = HmacEnvironmentLockKey(
    "coordinator-2026-11", b"synthetic-test-key-material-0002"
)
_DETERMINISTIC = {
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "deterministic_algorithms": True,
    "tf32_cudnn": False,
    "tf32_matmul": False,
}
_MARKERS = tuple(case.marker for case in FORBIDDEN_FIELD_CASES if case.marker)


def _declarations(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "interpreter": {"implementation": "cpython", "version": "3.12.7"},
        "platform": {
            "system": "linux",
            "machine": "x86_64",
            "hardware_class": "cuda",
            "accelerator_capability": "sm_80",
        },
        "packages": {
            "torch": "2.6.0",
            "transformers": "4.57.1",
            "peft": "0.17.0",
            "pyyaml": "6.0.2",
        },
        "backends": {"cuda": "12.4", "cudnn": "9.1.0"},
        "kernel_flags": dict(_DETERMINISTIC),
        "model_digest": _MODEL,
        "adapter_digest": _ADAPTER,
        "tokenizer_digest": _TOKENIZER,
        "dependency_lock_digest": _DEP_LOCK,
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(values.get(key), dict):
            values[key] = {**values[key], **value}
            values[key] = {k: v for k, v in values[key].items() if v is not _DROP}
        else:
            values[key] = value
    return values


class _Drop:
    pass


_DROP: Any = _Drop()


def _lock(**overrides: Any) -> TrainingEnvironmentLock:
    return build_training_environment_lock(**_declarations(**overrides))


def _round_lock(**overrides: Any) -> TrainingEnvironmentLock:
    return build_training_environment_lock(**_declarations(**overrides), signer=_KEY)


def _verify(candidate: TrainingEnvironmentLock, **kwargs: Any):
    kwargs.setdefault("verifier", _KEY)
    return verify_training_environment(_round_lock(), candidate, **kwargs)


def _located(result) -> set[tuple[str, str, str]]:
    return {
        (change.field, change.reason.value, change.decision.value)
        for change in result.changes
    }


# --- Determinism and integrity ------------------------------------------------


def test_lock_is_deterministic_and_normalises_spelling() -> None:
    first = _lock()
    reordered = build_training_environment_lock(
        **{
            **_declarations(),
            "packages": {
                "PyYAML": "6.0.2",
                "peft": "0.17.0",
                "Transformers": "4.57.1",
                "torch": "2.6.0",
            },
        }
    )
    assert first.lock_digest == reordered.lock_digest
    assert first.to_dict() == reordered.to_dict()
    assert first.lock_digest.startswith("sha256:")
    assert list(first.packages) == ["peft", "pyyaml", "torch", "transformers"]
    assert first.schema_version == TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        _lock().to_dict(), sort_keys=True
    )


def test_signature_does_not_change_the_lock_digest() -> None:
    unsigned = _lock()
    signed = unsigned.signed(_KEY)
    assert signed.lock_digest == unsigned.lock_digest
    assert signed.signature is not None
    assert signed.signature.key_id == "coordinator-2026-11"
    assert _KEY.verify(signed.signing_payload, signed.signature)
    assert not _OTHER_KEY.verify(signed.signing_payload, signed.signature)
    assert isinstance(_KEY, TrainingEnvironmentSigner)
    assert isinstance(_KEY, TrainingEnvironmentSignatureVerifier)


def test_round_trip_and_tamper_detection() -> None:
    stored = _round_lock().to_dict()
    assert TrainingEnvironmentLock.from_dict(stored).to_dict() == stored

    tampered = json.loads(json.dumps(stored))
    tampered["packages"]["torch"] = "2.6.1"
    with pytest.raises(TrainingEnvironmentLockError) as error:
        TrainingEnvironmentLock.from_dict(tampered)
    assert error.value.code is EnvironmentReason.LOCK_DIGEST_MISMATCH
    result = verify_training_environment(tampered, _lock(), verifier=_KEY)
    assert result.decision is EnvironmentDecision.DISALLOWED
    assert ("expected", "lock_digest_mismatch", "disallowed") in _located(result)
    assert result.expected_lock_digest is None

    extra = dict(stored, site_id="placeholder-site-id")
    with pytest.raises(TrainingEnvironmentLockError) as error:
        TrainingEnvironmentLock.from_dict(extra)
    assert error.value.code is EnvironmentReason.INVALID_LOCK

    drifted = dict(
        stored, schema_version="openmed.compliance.training_environment_lock.v2"
    )
    with pytest.raises(TrainingEnvironmentLockError) as error:
        TrainingEnvironmentLock.from_dict(drifted)
    assert error.value.code is EnvironmentReason.SCHEMA_VERSION_MISMATCH


def test_lock_digest_feeds_training_provenance() -> None:
    def provenance_hash(lock: TrainingEnvironmentLock) -> str:
        return compute_reproducibility_hash(
            recipe={"name": "synthetic"},
            data_manifest={"digest": _OTHER},
            base_model={"digest": _MODEL},
            git_sha="0" * 40,
            env_lock_digest=lock.lock_digest,
        )

    assert provenance_hash(_lock()) == provenance_hash(_lock())
    assert provenance_hash(_lock()) != provenance_hash(
        _lock(packages={"torch": "2.6.1"})
    )


# --- Equivalent, tolerated, disallowed ------------------------------------------


def test_identical_environment_is_equivalent() -> None:
    result = _verify(_lock())
    assert result.decision is EnvironmentDecision.EQUIVALENT
    assert result.allowed
    assert result.changes == ()
    assert result.expected_lock_digest == result.candidate_lock_digest
    result.raise_if_disallowed()


@pytest.mark.parametrize(
    ("overrides", "policy", "expected"),
    [
        (
            {"packages": {"pyyaml": "6.0.3"}},
            None,
            ("packages.pyyaml", "package_patch_changed"),
        ),
        (
            {"packages": {"rich": "14.1.0"}},
            None,
            ("packages.rich", "package_added"),
        ),
        (
            {"interpreter": {"version": "3.12.9"}},
            None,
            ("interpreter", "interpreter_patch_changed"),
        ),
        (
            {"backends": {"cudnn": "9.1.1"}},
            TrainingEnvironmentPolicy(backend_patch_drift=True),
            ("backends.cudnn", "backend_patch_changed"),
        ),
        (
            {"dependency_lock_digest": _OTHER},
            TrainingEnvironmentPolicy(tolerate_dependency_lock_change=True),
            ("dependency_lock_digest", "dependency_lock_changed"),
        ),
        (
            {"platform": {"system": "windows"}},
            TrainingEnvironmentPolicy(tolerate_platform_system_change=True),
            ("platform.system", "platform_changed"),
        ),
    ],
)
def test_tolerated_changes(
    overrides: dict[str, Any],
    policy: TrainingEnvironmentPolicy | None,
    expected: tuple[str, str],
) -> None:
    result = _verify(_lock(**overrides), policy=policy)
    assert result.decision is EnvironmentDecision.TOLERATED
    assert result.allowed
    assert _located(result) == {(*expected, "tolerated")}


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {"packages": {"torch": "2.6.1"}},
            ("packages.torch", "package_version_changed"),
        ),
        (
            {"packages": {"pyyaml": "6.1.0"}},
            ("packages.pyyaml", "package_version_changed"),
        ),
        ({"packages": {"peft": _DROP}}, ("packages.peft", "package_removed")),
        (
            {"packages": {"bitsandbytes": "0.45.0"}},
            ("packages.bitsandbytes", "package_added"),
        ),
        ({"backends": {"cuda": "12.6"}}, ("backends.cuda", "backend_version_changed")),
        (
            {"backends": {"cudnn": "9.1.1"}},
            ("backends.cudnn", "backend_version_changed"),
        ),
        ({"backends": {"cudnn": _DROP}}, ("backends.cudnn", "backend_removed")),
        ({"backends": {"nccl": "2.21.5"}}, ("backends.nccl", "backend_added")),
        ({"tokenizer_digest": _OTHER}, ("tokenizer_digest", "tokenizer_changed")),
        ({"tokenizer_digest": None}, ("tokenizer_digest", "tokenizer_changed")),
        ({"model_digest": _OTHER}, ("model_digest", "model_digest_changed")),
        ({"adapter_digest": None}, ("adapter_digest", "adapter_digest_changed")),
        (
            {"dependency_lock_digest": _OTHER},
            ("dependency_lock_digest", "dependency_lock_changed"),
        ),
        (
            {"interpreter": {"version": "3.13.1"}},
            ("interpreter", "interpreter_changed"),
        ),
        (
            {"interpreter": {"implementation": "pypy"}},
            ("interpreter", "interpreter_changed"),
        ),
        ({"platform": {"machine": "arm64"}}, ("platform.machine", "platform_changed")),
        ({"platform": {"system": "darwin"}}, ("platform.system", "platform_changed")),
        (
            {"platform": {"hardware_class": "rocm"}},
            ("platform.hardware_class", "hardware_class_changed"),
        ),
        (
            {"platform": {"accelerator_capability": "sm_90"}},
            ("platform.accelerator_capability", "accelerator_capability_changed"),
        ),
        (
            {"kernel_flags": {"cudnn_deterministic": False}},
            ("kernel_flags.cudnn_deterministic", "kernel_flags_changed"),
        ),
    ],
)
def test_disallowed_changes(
    overrides: dict[str, Any], expected: tuple[str, str]
) -> None:
    result = _verify(_lock(**overrides))
    assert result.decision is EnvironmentDecision.DISALLOWED
    assert not result.allowed
    assert _located(result) == {(*expected, "disallowed")}
    with pytest.raises(TrainingEnvironmentDisallowedError) as error:
        result.raise_if_disallowed()
    assert expected[1] in str(error.value)


def test_tolerated_and_disallowed_changes_combine_to_disallowed() -> None:
    result = _verify(_lock(packages={"pyyaml": "6.0.3", "torch": "2.7.0"}))
    assert result.decision is EnvironmentDecision.DISALLOWED
    assert result.reason_codes == ("package_patch_changed", "package_version_changed")


def test_unparseable_versions_never_count_as_patch_drift() -> None:
    base = _round_lock(packages={"pyyaml": "6"})
    result = verify_training_environment(
        base, _lock(packages={"pyyaml": "6.0"}), verifier=_KEY
    )
    assert result.reason_codes == ("package_version_changed",)


@pytest.mark.parametrize(
    "flags",
    [
        {**_DETERMINISTIC, "cudnn_benchmark": True},
        {**_DETERMINISTIC, "tf32_matmul": True},
        {**_DETERMINISTIC, "deterministic_algorithms": False},
        {},
    ],
)
def test_nondeterministic_kernels_are_disallowed(flags: dict[str, bool]) -> None:
    expected = _round_lock(kernel_flags=_flags_or_drop(flags))
    candidate = _lock(kernel_flags=_flags_or_drop(flags))
    result = verify_training_environment(expected, candidate, verifier=_KEY)
    assert result.reason_codes == ("nondeterministic_kernels",)
    relaxed = verify_training_environment(
        expected,
        candidate,
        verifier=_KEY,
        policy=TrainingEnvironmentPolicy(require_deterministic_kernels=False),
    )
    assert relaxed.decision is EnvironmentDecision.EQUIVALENT


def _flags_or_drop(flags: dict[str, bool]) -> dict[str, Any]:
    return {name: flags.get(name, _DROP) for name in _DETERMINISTIC}


def test_pinned_packages_follow_the_policy() -> None:
    assert {"torch", "transformers", "tokenizers", "bitsandbytes"} <= (
        DEFAULT_PINNED_PACKAGES
    )
    policy = TrainingEnvironmentPolicy(pinned_packages=frozenset({"PyYAML"}))
    assert policy.pinned_packages == frozenset({"pyyaml"})
    result = _verify(
        _lock(packages={"pyyaml": "6.0.3", "torch": "2.6.1"}), policy=policy
    )
    assert _located(result) == {
        ("packages.pyyaml", "package_version_changed", "disallowed"),
        ("packages.torch", "package_patch_changed", "tolerated"),
    }
    with pytest.raises(ValueError):
        TrainingEnvironmentPolicy(require_signature="yes")  # type: ignore[arg-type]


# --- Signatures -----------------------------------------------------------------


def test_signature_failures_are_disallowed() -> None:
    unsigned = verify_training_environment(_lock(), _lock(), verifier=_KEY)
    assert _located(unsigned) == {
        ("expected.signature", "signature_missing", "disallowed")
    }
    no_verifier = verify_training_environment(_round_lock(), _lock())
    assert no_verifier.reason_codes == ("signature_unverifiable",)
    wrong_key = verify_training_environment(_round_lock(), _lock(), verifier=_OTHER_KEY)
    assert wrong_key.reason_codes == ("signature_invalid",)
    bad_candidate = verify_training_environment(
        _round_lock(), _lock().signed(_OTHER_KEY), verifier=_KEY
    )
    assert _located(bad_candidate) == {
        ("candidate.signature", "signature_invalid", "disallowed")
    }
    relaxed = verify_training_environment(
        _lock(), _lock(), policy=TrainingEnvironmentPolicy(require_signature=False)
    )
    assert relaxed.decision is EnvironmentDecision.EQUIVALENT


def test_failing_verifier_fails_closed() -> None:
    class Broken:
        def verify(
            self, payload: bytes, signature: TrainingEnvironmentSignature
        ) -> bool:
            raise RuntimeError("placeholder free-form message")

    result = verify_training_environment(_round_lock(), _lock(), verifier=Broken())
    assert result.reason_codes == ("signature_invalid",)
    assert "placeholder" not in json.dumps(result.to_dict())


def test_hmac_key_material_is_never_exposed() -> None:
    assert "synthetic-test-key" not in repr(_KEY)
    signed = _round_lock()
    assert "synthetic-test-key" not in json.dumps(signed.to_dict())
    with pytest.raises(ValueError):
        HmacEnvironmentLockKey("coordinator", b"short")
    with pytest.raises(ValueError):
        HmacEnvironmentLockKey("bad key id", b"k" * 32)
    with pytest.raises(TrainingEnvironmentLockError):
        TrainingEnvironmentSignature("hmac-sha256", "coordinator", "not-hex")


# --- Capture --------------------------------------------------------------------


def test_capture_reads_versions_without_paths_or_host_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = {"torch": "2.6.0+cu124", "numpy": "2.1.3"}

    def fake_version(name: str) -> str:
        if name not in installed:
            raise module.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(module.metadata, "version", fake_version)
    lock = capture_training_environment(
        model_digest=_MODEL,
        hardware_class="cuda",
        accelerator_capability="sm_80",
        packages=("torch", "NumPy", "transformers"),
        backends={"cuda": "12.4"},
        kernel_flags=_DETERMINISTIC,
    )
    assert dict(lock.packages) == {"numpy": "2.1.3", "torch": "2.6.0+cu124"}
    assert lock.interpreter["version"] == platform.python_version()
    assert lock.interpreter["implementation"] == sys.implementation.name
    assert lock.platform["machine"] and lock.platform["system"]

    rendered = json.dumps(lock.to_dict())
    for private in {
        sys.prefix,
        sys.executable,
        os.path.expanduser("~"),
        platform.node(),
    }:
        if private and len(private) > 3:
            assert private not in rendered
    assert "PATH" not in rendered


def test_capture_is_reproducible_in_one_process() -> None:
    first = capture_training_environment(
        model_digest=_MODEL, kernel_flags=_DETERMINISTIC
    )
    second = capture_training_environment(
        model_digest=_MODEL, kernel_flags=_DETERMINISTIC
    )
    assert first.lock_digest == second.lock_digest
    result = verify_training_environment(first.signed(_KEY), second, verifier=_KEY)
    assert result.decision is EnvironmentDecision.EQUIVALENT


def test_capture_and_verify_make_no_network_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    lock = capture_training_environment(
        model_digest=_MODEL, kernel_flags=_DETERMINISTIC
    )
    assert verify_training_environment(lock.signed(_KEY), lock, verifier=_KEY).allowed


def test_capture_does_not_import_training_frameworks() -> None:
    code = (
        "import sys\n"
        "from openmed.compliance.assurance.training_environment import "
        "capture_training_environment\n"
        "capture_training_environment(model_digest='sha256:' + 'a' * 64)\n"
        "print(','.join(m for m in ('torch', 'transformers', 'peft', 'mlx',"
        " 'bitsandbytes', 'flwr') if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""


def test_digest_helpers_reuse_the_release_hashing_rules(tmp_path: Path) -> None:
    first = tmp_path / "a" / "tokenizer.json"
    second = tmp_path / "elsewhere" / "tokenizer.json"
    for path in (first, second):
        path.parent.mkdir()
        path.write_bytes(b'{"model": "synthetic"}')
    digest = compute_tokenizer_digest({"tokenizer.json": first})
    assert digest == compute_tokenizer_digest({"tokenizer.json": second})
    assert digest == compute_tokenizer_digest(
        {"tokenizer.json": b'{"model": "synthetic"}'}
    )
    assert digest != compute_tokenizer_digest({"tokenizer.json": b"{}"})
    assert str(tmp_path) not in digest
    with pytest.raises(TrainingEnvironmentLockError):
        compute_tokenizer_digest({"../tokenizer.json": b"{}"})
    with pytest.raises(TrainingEnvironmentLockError):
        compute_tokenizer_digest({})

    lock_file = tmp_path / "uv.lock"
    lock_file.write_bytes(b"version = 1\n")
    lock = build_training_environment_lock(
        **{**_declarations(), "dependency_lock_digest": None},
        dependency_lock=lock_file,
    )
    assert lock.dependency_lock_digest == compute_dependency_lock_digest(lock_file)
    with pytest.raises(TrainingEnvironmentLockError):
        build_training_environment_lock(**_declarations(), dependency_lock=lock_file)
    with pytest.raises(TrainingEnvironmentLockError):
        build_training_environment_lock(
            **{**_declarations(), "dependency_lock_digest": None},
            dependency_lock=tmp_path / "missing.lock",
        )


# --- Validation and value-free output -------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"platform": {"hardware_class": "placeholder-site-id"}},
        {"platform": {"system": "placeholder free-form message"}},
        {"platform": {"node": "placeholder-client-id"}},
        {"interpreter": {"version": "placeholder free-form message"}},
        {"interpreter": {"path": "/placeholder/path"}},
        {"packages": {"placeholder free-form message": "1.0"}},
        {"packages": {"torch": "https://placeholder.invalid/endpoint"}},
        {"backends": {"Placeholder-Site-Id": "1.0"}},
        {"kernel_flags": {"placeholder_flag": True}},
        {"kernel_flags": {"deterministic_algorithms": 1}},
        {"model_digest": "/placeholder/path"},
        {"adapter_digest": "placeholder-client-id"},
    ],
)
def test_malformed_declarations_are_rejected_without_echoing_values(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(TrainingEnvironmentLockError) as error:
        _lock(**overrides)
    assert error.value.code is EnvironmentReason.INVALID_LOCK
    for marker in _MARKERS:
        assert marker not in str(error.value)
        assert marker not in repr(error.value)


def test_too_many_packages_are_rejected() -> None:
    with pytest.raises(TrainingEnvironmentLockError):
        _lock(packages={f"pkg{index}": "1.0" for index in range(513)})


def test_reports_never_carry_versions_or_digests() -> None:
    expected = _round_lock()
    candidate = _lock(
        packages={"torch": "2.7.0"},
        backends={"cuda": "12.8"},
        model_digest=_OTHER,
        interpreter={"version": "3.13.0"},
    )
    result = verify_training_environment(expected, candidate, verifier=_KEY)
    rendered = json.dumps([change.to_dict() for change in result.changes])
    for value in ("2.7.0", "2.6.0", "12.8", "12.4", "3.13.0", _OTHER, _MODEL):
        assert value not in rendered
    with pytest.raises(TrainingEnvironmentDisallowedError) as error:
        result.raise_if_disallowed()
    for value in ("2.7.0", "12.8", _OTHER):
        assert value not in str(error.value)
    report = result.to_dict()
    assert set(report) == {
        "schema_version",
        "decision",
        "allowed",
        "reason_codes",
        "changes",
        "expected_lock_digest",
        "candidate_lock_digest",
    }


def test_garbage_inputs_are_disallowed_not_raised() -> None:
    result = verify_training_environment(
        {"site_id": "placeholder-site-id"}, ["placeholder example text"], verifier=_KEY
    )
    assert result.decision is EnvironmentDecision.DISALLOWED
    assert result.reason_codes == ("invalid_lock",)
    assert {change.field for change in result.changes} == {"candidate", "expected"}
    rendered = json.dumps(result.to_dict())
    for marker in _MARKERS:
        assert marker not in rendered
    with pytest.raises(TypeError):
        verify_training_environment(_lock(), _lock(), policy="strict")  # type: ignore[arg-type]


def test_lock_satisfies_the_environment_lock_protocol_shape() -> None:
    lock = _round_lock()
    assert isinstance(lock.lock_digest, str)
    assert lock.to_dict()["lock_digest"] == lock.lock_digest
    assert lock.deterministic
    assert {reason.value for reason in EnvironmentReason} >= {
        "package_version_changed",
        "tokenizer_changed",
        "nondeterministic_kernels",
        "signature_invalid",
    }


def test_public_errors_are_rooted_under_openmed_error() -> None:
    error = TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.code is EnvironmentReason.INVALID_LOCK
    assert str(error) == "training environment lock rejected: invalid_lock"
    assert TrainingEnvironmentLockError.code == "training_environment_lock_error"
    disallowed = TrainingEnvironmentDisallowedError("training environment disallowed")
    assert isinstance(disallowed, ValueError)
    assert isinstance(disallowed, OpenMedError)
    assert disallowed.code == "training_environment_disallowed_error"
