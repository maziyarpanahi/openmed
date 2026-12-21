"""Offline tests for immutable federated round manifests."""

from __future__ import annotations

import copy
import json
import warnings
from datetime import timedelta
from typing import Any

import pytest

from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    REQUIRED_FEDERATED_MECHANISMS,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.round_manifest import (
    FEDERATED_ROUND_MANIFEST_ERROR_CODES,
    FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION,
    FederatedCohortPolicy,
    FederatedOptimizerSettings,
    FederatedRoundManifest,
    FederatedRoundManifestError,
    FederatedRoundPrivacy,
    check_round_executable,
    verify_round_manifest,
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
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

GOLDEN_DIGEST = (
    "sha256:ef3bca772e52f1797d90a986a27bb081bcde8900504dbd302d8511456f484db0"
)
_NESTED = ("update_policy", "optimizer", "privacy", "cohort", "schedule")


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        return call(*args, **kwargs)


def _payload() -> dict[str, Any]:
    return synthetic_round_manifest().to_dict()


def _rejection(payload: object) -> FederatedRoundManifestError:
    parse = (
        FederatedRoundManifest.from_json
        if isinstance(payload, str)
        else FederatedRoundManifest.from_dict
    )
    with pytest.raises(FederatedRoundManifestError) as error:
        _quiet(parse, payload)
    assert error.value.code in FEDERATED_ROUND_MANIFEST_ERROR_CODES
    assert error.value.__cause__ is None
    return error.value


def test_manifest_is_canonical_byte_stable_and_digest_pinned() -> None:
    manifest = synthetic_round_manifest()
    payload = manifest.to_dict()

    assert manifest.digest == GOLDEN_DIGEST
    assert payload["schema_version"] == FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION
    assert payload["expected_metrics"] == ["direct_id_recall", "safe_completion_rate"]
    assert manifest.to_json() == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    parsed = _quiet(FederatedRoundManifest.from_json, manifest.to_json())
    assert parsed == manifest
    assert parsed.to_json() == manifest.to_json()
    assert parsed.digest == GOLDEN_DIGEST
    reordered = _payload()
    reordered["expected_metrics"].reverse()
    reordered["update_policy"]["parameters"].reverse()
    assert _quiet(FederatedRoundManifest.from_dict, reordered).digest == GOLDEN_DIGEST


def test_integer_valued_floats_normalize_to_the_same_digest() -> None:
    payload = _payload()
    payload["privacy"]["clipping_norm"] = 1
    payload["privacy"]["target_epsilon"] = 8

    assert _quiet(FederatedRoundManifest.from_dict, payload).digest == GOLDEN_DIGEST


def test_manifest_and_nested_records_are_immutable() -> None:
    manifest = synthetic_round_manifest()
    with pytest.raises(AttributeError):
        manifest.round_index = 1  # type: ignore[misc]
    with pytest.raises(AttributeError):
        manifest.privacy.noise_multiplier = 0.0  # type: ignore[misc]
    exported = manifest.to_dict()
    exported["update_policy"]["parameters"].clear()
    assert manifest.to_dict() == _payload()


def test_verification_detects_digest_drift_and_malformed_references() -> None:
    manifest = synthetic_round_manifest()
    verified = _quiet(
        verify_round_manifest, manifest.to_json(), expected_digest=GOLDEN_DIGEST
    )
    assert verified == manifest

    for field, value in (
        ("round_index", 1),
        ("previous_manifest_digest", "sha256:" + "d" * 64),
    ):
        drifted = _payload()
        drifted["round_index"] = 1
        drifted["previous_manifest_digest"] = "sha256:" + "d" * 64
        drifted[field] = value
        with pytest.raises(FederatedRoundManifestError) as error:
            _quiet(
                verify_round_manifest,
                json.dumps(drifted),
                expected_digest=GOLDEN_DIGEST,
            )
        assert error.value.code == "digest_mismatch"
        assert GOLDEN_DIGEST not in str(error.value)
    drifted = _payload()
    drifted["optimizer"]["learning_rate"] = 0.002
    with pytest.raises(FederatedRoundManifestError) as error:
        _quiet(
            verify_round_manifest, json.dumps(drifted), expected_digest=GOLDEN_DIGEST
        )
    assert error.value.code == "digest_mismatch"
    for reference in ("", GOLDEN_DIGEST.upper(), GOLDEN_DIGEST[:-1]):
        with pytest.raises(FederatedRoundManifestError) as error:
            _quiet(verify_round_manifest, manifest.to_json(), expected_digest=reference)
        assert error.value.code == "invalid_digest"


def test_verification_binds_the_protocol_profile() -> None:
    manifest = synthetic_round_manifest()
    verified = _quiet(
        verify_round_manifest,
        manifest.to_json(),
        expected_digest=manifest.digest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    )
    assert verified.protocol_profile_digest == DEFAULT_FEDERATED_PROTOCOL_PROFILE.digest

    narrow = FederatedProtocolProfile(
        protocol_version="v1",
        mechanisms=tuple(REQUIRED_FEDERATED_MECHANISMS),
        round_phases=DEFAULT_FEDERATED_PROTOCOL_PROFILE.round_phases,
        trust_assumptions=DEFAULT_FEDERATED_PROTOCOL_PROFILE.trust_assumptions,
        threats=DEFAULT_FEDERATED_PROTOCOL_PROFILE.threats,
    )
    with pytest.raises(FederatedRoundManifestError) as error:
        _quiet(
            verify_round_manifest,
            manifest.to_json(),
            expected_digest=manifest.digest,
            profile=narrow,
        )
    assert error.value.code == "profile_mismatch"

    noisy_under_narrow = synthetic_round_manifest(protocol_profile_digest=narrow.digest)
    with pytest.raises(FederatedRoundManifestError) as error:
        _quiet(
            verify_round_manifest,
            noisy_under_narrow.to_json(),
            expected_digest=noisy_under_narrow.digest,
            profile=narrow,
        )
    assert error.value.code == "profile_disallows_mechanism"

    plain = synthetic_round_manifest(
        protocol_profile_digest=narrow.digest,
        update_policy=synthetic_update_policy(require_clipped=False),
        privacy=FederatedRoundPrivacy(minimum_group_size=10),
    )
    assert plain.privacy.mechanisms == {FederatedMechanism.MINIMUM_GROUP_THRESHOLD}
    assert _quiet(
        verify_round_manifest,
        plain.to_json(),
        expected_digest=plain.digest,
        profile=narrow,
    )


@pytest.mark.parametrize("level", [None, *_NESTED, "parameter"])
def test_unknown_fields_fail_closed_at_every_level(level: str | None) -> None:
    for case in FORBIDDEN_FIELD_CASES:
        payload = copy.deepcopy(_payload())
        if level is None:
            target = payload
        elif level == "parameter":
            target = payload["update_policy"]["parameters"][0]
        else:
            target = payload[level]
        target[case.field] = case.value
        for candidate in (payload, json.dumps(payload)):
            error = _rejection(candidate)
            assert error.code in {"invalid_fields", "invalid_schedule"}
            if case.marker:
                assert case.marker not in str(error)


@pytest.mark.parametrize("level", [None, *_NESTED])
def test_missing_fields_fail_closed(level: str | None) -> None:
    payload = _payload()
    target = payload if level is None else payload[level]
    target.pop(sorted(target)[0])
    assert _rejection(payload).code in {"invalid_fields", "invalid_schedule"}


@pytest.mark.parametrize(
    "path,value,code",
    [
        (("schema_version",), "openmed.training.federated.round_manifest.v0", None),
        (("federation_ref",), "charter-placeholder", "invalid_digest"),
        (("protocol_profile_digest",), "sha256:" + "Z" * 64, "invalid_digest"),
        (("round_index",), -1, "invalid_round_binding"),
        (("round_index",), 1, "invalid_round_binding"),
        (("round_index",), True, "invalid_round_binding"),
        (("previous_manifest_digest",), "sha256:" + "d" * 64, "invalid_round_binding"),
        (("update_policy", "model_digest"), "sha256:00", "invalid_update_policy"),
        (("update_policy", "adapter_format"), "lora", "invalid_update_policy"),
        (("update_policy", "max_total_elements"), 10, "invalid_update_policy"),
        (("optimizer", "name"), "lbfgs", "invalid_optimizer"),
        (("optimizer", "learning_rate"), 0, "invalid_optimizer"),
        (("optimizer", "learning_rate"), True, "invalid_optimizer"),
        (("optimizer", "local_epochs"), 0, "invalid_optimizer"),
        (("optimizer", "batch_size"), 1.5, "invalid_optimizer"),
        (("privacy", "minimum_group_size"), 4, "invalid_privacy"),
        (("privacy", "clipping_norm"), None, "invalid_privacy"),
        (("privacy", "noise_multiplier"), -1, "invalid_privacy"),
        (("privacy", "target_delta"), 0.5, "invalid_privacy"),
        (("privacy", "target_epsilon"), None, "invalid_privacy"),
        (("cohort", "minimum_participants"), 9, "invalid_cohort"),
        (("cohort", "maximum_participants"), 5, "invalid_cohort"),
        (("cohort", "minimum_example_count_band"), 500, "invalid_cohort"),
        (("schedule", "schema_version"), "x", "invalid_schedule"),
        (("expected_metrics",), ["Not A Metric"], "invalid_metrics"),
        (("expected_metrics",), ["a", "a"], "invalid_metrics"),
    ],
)
def test_malformed_values_fail_with_stable_codes(
    path: tuple[str, ...], value: object, code: str | None
) -> None:
    payload = _payload()
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert _rejection(payload).code == (code or "unsupported_schema")


def test_cross_field_rules_hold() -> None:
    with pytest.raises(FederatedRoundManifestError) as error:
        synthetic_round_manifest(
            update_policy=synthetic_update_policy(require_clipped=False)
        )
    assert error.value.code == "invalid_privacy"
    with pytest.raises(FederatedRoundManifestError) as error:
        synthetic_round_manifest(privacy=FederatedRoundPrivacy(minimum_group_size=10))
    assert error.value.code == "invalid_privacy"
    with pytest.raises(FederatedRoundManifestError) as error:
        FederatedRoundPrivacy(minimum_group_size=10, target_epsilon=1.0)
    assert error.value.code == "invalid_privacy"
    with pytest.raises(FederatedRoundManifestError) as error:
        FederatedRoundPrivacy(minimum_group_size=10, noise_multiplier=1.0)
    assert error.value.code == "invalid_privacy"
    second = synthetic_round_manifest(
        round_index=1, previous_manifest_digest=GOLDEN_DIGEST
    )
    assert second.previous_manifest_digest == GOLDEN_DIGEST
    with pytest.raises(FederatedRoundManifestError) as error:
        synthetic_round_manifest(optimizer=FederatedCohortPolicy)  # type: ignore[arg-type]
    assert error.value.code == "invalid_optimizer"


def test_manifest_has_no_seed_or_identity_fields() -> None:
    fields = set(FederatedRoundManifest.__dataclass_fields__)
    for record in (FederatedOptimizerSettings, FederatedRoundPrivacy):
        fields |= set(record.__dataclass_fields__)
    assert not {name for name in fields if "seed" in name}
    assert not fields & {case.field for case in FORBIDDEN_FIELD_CASES}


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        "{",
        '{"schema_version": "a", "schema_version": "b"}',
        json.dumps(_payload()).replace("1.1", "NaN"),
        json.dumps(_payload()).replace("1.1", "1e400"),
        " " * (1024 * 1024 + 1),
    ],
)
def test_strict_json_fails_closed(payload: str) -> None:
    assert _rejection(payload).code in {
        "invalid_fields",
        "invalid_json",
        "invalid_privacy",
    }


def test_execution_requires_collecting_state_and_submission_window() -> None:
    manifest = synthetic_round_manifest()
    collecting = FederatedRoundLifecycle(state=FederatedRoundState.COLLECTING)
    inside = SYNTHETIC_ROUND_START + timedelta(hours=1, minutes=30)

    check_round_executable(manifest, lifecycle=collecting, now=inside)
    for state in FederatedRoundState:
        if state is FederatedRoundState.COLLECTING:
            continue
        with pytest.raises(FederatedRoundManifestError) as error:
            check_round_executable(
                manifest, lifecycle=FederatedRoundLifecycle(state=state), now=inside
            )
        assert error.value.code == "not_executable_state"
    for moment in (
        SYNTHETIC_ROUND_START,
        SYNTHETIC_ROUND_START + timedelta(hours=2),
        SYNTHETIC_ROUND_START + timedelta(days=1),
        inside.replace(tzinfo=None),
    ):
        with pytest.raises(FederatedRoundManifestError) as error:
            check_round_executable(manifest, lifecycle=collecting, now=moment)
        assert error.value.code == "outside_submission_window"
    with pytest.raises(TypeError):
        check_round_executable(manifest.to_dict(), lifecycle=collecting, now=inside)  # type: ignore[arg-type]


def test_parsing_warns_once_per_process() -> None:
    manifest = synthetic_round_manifest()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            verify_round_manifest(manifest.to_json(), expected_digest=manifest.digest)
    assert [item.category for item in caught] == [OpenMedExperimentalWarning]
    assert caught[0].filename == __file__


def test_manifest_error_is_rooted_and_keeps_its_code() -> None:
    import pickle

    from openmed.core.errors import OpenMedError

    error = FederatedRoundManifestError("digest_mismatch", "digest does not match")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "digest_mismatch"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored)) == (error.code, str(error))
