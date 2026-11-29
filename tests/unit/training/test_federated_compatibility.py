"""Offline tests for the federated capability-compatibility preflight (#2982)."""

from __future__ import annotations

import hashlib
import json
import pickle
import socket
from pathlib import Path
from typing import Any

import pytest

import openmed.training as training
from openmed.core.errors import OpenMedError
from openmed.training import federated_compatibility as compat_module
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.protocol import (
    REQUIRED_FEDERATED_MECHANISMS,
    FederatedMechanism,
)
from openmed.training.federated.round_manifest import verify_round_manifest
from openmed.training.federated_compatibility import (
    FEDERATED_COMPATIBILITY_SCHEMA_VERSION,
    FEDERATED_REQUIREMENT_ERROR_CODES,
    FEDERATED_REQUIREMENT_FIELDS,
    FEDERATED_REQUIREMENT_REASON_CODES,
    FederatedKernelRequirement,
    FederatedRequirementError,
    FederatedRequirementFinding,
    FederatedRequirementReasonCode,
    FederatedRequirementReport,
    FederatedRequirementVerdict,
    FederatedRoundRequirement,
    check_federated_compatibility,
    verify_round_requirement,
)
from openmed.utils.stability import read_module_stability
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

Reason = FederatedRequirementReasonCode
Verdict = FederatedRequirementVerdict

SENTINEL = "synthetic_private_sentinel_2982"
BASE_MECHANISMS = tuple(sorted(REQUIRED_FEDERATED_MECHANISMS, key=lambda m: m.value))
NOISE_MECHANISMS = (
    *BASE_MECHANISMS,
    FederatedMechanism.L2_UPDATE_CLIPPING,
    FederatedMechanism.GAUSSIAN_DP_NOISE,
)
_GOLDEN_REQUIREMENT_DIGEST = (
    "sha256:5d05c01608a5ebe14cc57d7b0ba3524c186c3e6c4f370c0f8a6a4ea1cf77f9fa"
)
_GOLDEN_REPORT_SHA256 = (
    "4bc15fb9a3330092d1fec2571c6ba1c7b01abdabfd54d8b84026ee93174f1fdd"
)


def _requirement(**changes: Any) -> FederatedRoundRequirement:
    values: dict[str, Any] = {
        "protocol_version": "v1",
        "mechanisms": NOISE_MECHANISMS,
        "training_backends": (FederatedTrainingBackend.TORCH,),
        "adapter_format": FederatedAdapterFormat.DENSE,
        "resource_class": FederatedResourceClass.MEDIUM,
        "deterministic_kernels": FederatedKernelRequirement.NOT_REQUIRED,
    }
    values.update(changes)
    return FederatedRoundRequirement(**values)


def _limits(**changes: Any) -> FederatedPrivacyLimits:
    values: dict[str, Any] = {
        "minimum_group_size": 10,
        "requires_clipping": True,
        "requires_dp_noise": True,
        "max_epsilon": 8.0,
        "max_delta": 1e-5,
    }
    values.update(changes)
    return FederatedPrivacyLimits(**values)


def _capabilities(**changes: Any) -> FederatedClientCapabilities:
    values: dict[str, Any] = {
        "protocol_versions": ("v1",),
        "mechanisms": NOISE_MECHANISMS,
        "training_backends": (FederatedTrainingBackend.TORCH,),
        "adapter_formats": (FederatedAdapterFormat.DENSE,),
        "resource_class": FederatedResourceClass.MEDIUM,
        "deterministic_kernels": False,
        "example_count_band": FederatedExampleCountBand.FROM_1000_TO_9999,
        "privacy_limits": _limits(),
    }
    values.update(changes)
    return FederatedClientCapabilities(**values)


def _no_limits() -> FederatedPrivacyLimits:
    return _limits(
        requires_clipping=False,
        requires_dp_noise=False,
        max_epsilon=None,
        max_delta=None,
    )


def _outcome(report: FederatedRequirementReport, field: str) -> Reason:
    (reason,) = [
        item.reason
        for item in report.findings
        if item.field == field and not item.informational
    ]
    return reason


def _error(call: Any, *args: Any, **kwargs: Any) -> FederatedRequirementError:
    with pytest.raises(FederatedRequirementError) as caught:
        call(*args, **kwargs)
    error = caught.value
    assert error.code in FEDERATED_REQUIREMENT_ERROR_CODES
    message = str(error).replace("JSON", "json")
    assert message == message.lower()
    return error


def _cannot_reach_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("network access attempted")


# --- constants --------------------------------------------------------------


def test_schema_version_and_closed_vocabularies() -> None:
    assert (
        FEDERATED_COMPATIBILITY_SCHEMA_VERSION
        == "openmed.training.federated_compatibility.v1"
    )
    assert FEDERATED_REQUIREMENT_REASON_CODES == tuple(
        sorted(Reason, key=lambda code: code.value)
    )
    assert len(set(FEDERATED_REQUIREMENT_REASON_CODES)) == len(Reason) == 18
    assert FEDERATED_REQUIREMENT_FIELDS == (
        "protocol_version",
        "mechanisms",
        "privacy_limits",
        "training_backends",
        "adapter_format",
        "resource_class",
        "deterministic_kernels",
        "example_count_band",
    )
    assert {str(item) for item in Verdict} == {
        "compatible",
        "review_required",
        "incompatible",
    }
    assert [str(item) for item in FederatedKernelRequirement] == [
        "required",
        "preferred",
        "not_required",
    ]


def test_every_reason_maps_to_one_verdict() -> None:
    for reason in Reason:
        field = next(
            field for field in FEDERATED_REQUIREMENT_FIELDS if _fits(field, reason)
        )
        assert FederatedRequirementFinding(field, reason).verdict in set(Verdict)


def _fits(field: str, reason: Reason) -> bool:
    try:
        FederatedRequirementFinding(field, reason)
    except FederatedRequirementError:
        return False
    return True


# --- requirement record -----------------------------------------------------


def test_requirement_normalizes_member_order() -> None:
    shuffled = _requirement(
        mechanisms=tuple(reversed(NOISE_MECHANISMS)),
        training_backends=(
            FederatedTrainingBackend.TORCH,
            FederatedTrainingBackend.MLX,
        ),
    )
    assert list(shuffled.mechanisms) == sorted(
        NOISE_MECHANISMS, key=lambda member: member.value
    )
    assert shuffled.training_backends == (
        FederatedTrainingBackend.MLX,
        FederatedTrainingBackend.TORCH,
    )
    assert (
        shuffled.digest
        == _requirement(
            training_backends=(
                FederatedTrainingBackend.MLX,
                FederatedTrainingBackend.TORCH,
            )
        ).digest
    )


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        (
            {"schema_version": "openmed.training.federated_compatibility.v2"},
            "unsupported_schema",
        ),
        ({"protocol_version": 1}, "invalid_protocol_version"),
        ({"protocol_version": "v0"}, "invalid_protocol_version"),
        ({"protocol_version": "1"}, "invalid_protocol_version"),
        ({"protocol_version": "v1\n"}, "invalid_protocol_version"),
        ({"mechanisms": ()}, "invalid_mechanisms"),
        ({"mechanisms": list(NOISE_MECHANISMS)}, "invalid_mechanisms"),
        ({"mechanisms": (*BASE_MECHANISMS, BASE_MECHANISMS[0])}, "invalid_mechanisms"),
        ({"mechanisms": ("sha256_digest",)}, "invalid_mechanisms"),
        ({"mechanisms": BASE_MECHANISMS[1:]}, "missing_required_mechanism"),
        (
            {"mechanisms": (*BASE_MECHANISMS, FederatedMechanism.GAUSSIAN_DP_NOISE)},
            "missing_mechanism_prerequisite",
        ),
        ({"training_backends": ()}, "invalid_training_backends"),
        ({"training_backends": ("torch",)}, "invalid_training_backends"),
        (
            {
                "training_backends": (
                    FederatedTrainingBackend.TORCH,
                    FederatedTrainingBackend.TORCH,
                )
            },
            "invalid_training_backends",
        ),
        ({"adapter_format": "dense"}, "invalid_adapter_format"),
        ({"resource_class": "medium"}, "invalid_resource_class"),
        ({"deterministic_kernels": True}, "invalid_deterministic_kernels"),
        ({"deterministic_kernels": "required"}, "invalid_deterministic_kernels"),
    ],
)
def test_requirement_rejects_malformed_fields(
    changes: dict[str, Any], code: str
) -> None:
    error = _error(_requirement, **changes)
    assert error.code == code


def test_requirement_without_noise_is_valid() -> None:
    requirement = _requirement(mechanisms=BASE_MECHANISMS)
    assert FederatedMechanism.GAUSSIAN_DP_NOISE not in requirement.mechanisms


def test_requirement_digest_is_domain_separated_and_pinned() -> None:
    requirement = _requirement()
    canonical = json.dumps(
        requirement.to_dict(), sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    assert requirement.digest != "sha256:" + hashlib.sha256(canonical).hexdigest()
    assert requirement.digest == _GOLDEN_REQUIREMENT_DIGEST


@pytest.mark.parametrize(
    "changes",
    [
        {"protocol_version": "v2"},
        {"mechanisms": BASE_MECHANISMS},
        {"training_backends": (FederatedTrainingBackend.MLX,)},
        {"resource_class": FederatedResourceClass.LARGE},
        {"deterministic_kernels": FederatedKernelRequirement.REQUIRED},
    ],
)
def test_requirement_digest_changes_with_every_field(changes: dict[str, Any]) -> None:
    assert _requirement(**changes).digest != _requirement().digest


def test_requirement_round_trips_through_dict_and_json() -> None:
    requirement = _requirement(
        deterministic_kernels=FederatedKernelRequirement.PREFERRED
    )
    assert FederatedRoundRequirement.from_dict(requirement.to_dict()) == requirement
    text = requirement.to_json()
    assert text.endswith("}\n")
    assert text == requirement.to_json()
    assert FederatedRoundRequirement.from_json(text) == requirement
    assert list(json.loads(text)) == sorted(requirement.to_dict())


# --- strict parsing ---------------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda payload: payload.pop("mechanisms"), "invalid_fields"),
        (lambda payload: payload.update(site_name=SENTINEL), "invalid_fields"),
        (
            lambda payload: payload.update(mechanisms=["unknown_mechanism"]),
            "invalid_mechanisms",
        ),
        (
            lambda payload: payload.update(mechanisms="sha256_digest"),
            "invalid_mechanisms",
        ),
        (lambda payload: payload.update(mechanisms=[]), "invalid_mechanisms"),
        (
            lambda payload: payload.update(training_backends=["tensorflow"]),
            "invalid_training_backends",
        ),
        (
            lambda payload: payload.update(adapter_format="lora_factors"),
            "invalid_adapter_format",
        ),
        (
            lambda payload: payload.update(resource_class="huge"),
            "invalid_resource_class",
        ),
        (
            lambda payload: payload.update(deterministic_kernels=True),
            "invalid_deterministic_kernels",
        ),
        (
            lambda payload: payload.update(deterministic_kernels="optional"),
            "invalid_deterministic_kernels",
        ),
        (
            lambda payload: payload.update(
                deterministic_kernels=FederatedKernelRequirement.REQUIRED
            ),
            "invalid_deterministic_kernels",
        ),
        (
            lambda payload: payload.update(protocol_version=1),
            "invalid_protocol_version",
        ),
        (lambda payload: payload.update(schema_version=None), "unsupported_schema"),
    ],
)
def test_unknown_or_malformed_requirements_fail_closed(mutate: Any, code: str) -> None:
    payload = _requirement().to_dict()
    mutate(payload)
    error = _error(FederatedRoundRequirement.from_dict, payload)
    assert error.code == code
    assert SENTINEL not in str(error)


@pytest.mark.parametrize("payload", [None, [], "{}", {1: "v1"}])
def test_from_dict_rejects_non_mappings(payload: object) -> None:
    assert _error(FederatedRoundRequirement.from_dict, payload).code == "invalid_fields"


@pytest.mark.parametrize(
    "case",
    FORBIDDEN_FIELD_CASES,
    ids=[case.reason_code for case in FORBIDDEN_FIELD_CASES],
)
def test_forbidden_field_is_rejected_without_echo(case: Any) -> None:
    payload = _requirement().to_dict()
    payload[case.field] = case.value
    error = _error(FederatedRoundRequirement.from_dict, payload)
    assert error.code == "invalid_fields"
    assert case.field not in str(error)
    if case.marker is not None:
        assert case.marker not in str(error)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        "{" + " " * (16 * 1024) + "}",
        "[" * 5 + "]" * 5,
        '{"a": [[[["deep"]]]]}',
        "[" * 5000,
        '{"protocol_version": 1}',
        '{"protocol_version": 1.5}',
        '{"protocol_version": NaN}',
        '{"protocol_version": Infinity}',
        '{"protocol_version": ' + "9" * 5000 + "}",
        '{"schema_version": "a", "schema_version": "b"}',
    ],
)
def test_from_json_is_bounded_and_strict(text: str) -> None:
    error = _error(FederatedRoundRequirement.from_json, text)
    assert error.code in {"invalid_json", "invalid_fields"}
    assert "9999" not in str(error)


def test_from_json_rejects_duplicate_keys_of_a_valid_requirement() -> None:
    text = _requirement().to_json()
    duplicated = text.replace(
        '"resource_class"', '"resource_class": "small",\n  "resource_class"'
    )
    assert (
        _error(FederatedRoundRequirement.from_json, duplicated).code == "invalid_json"
    )


def test_from_json_depth_check_ignores_brackets_inside_strings() -> None:
    payload = _requirement().to_dict()
    payload["protocol_version"] = '[[[[[[[[\\"{{{{'
    error = _error(FederatedRoundRequirement.from_json, json.dumps(payload))
    assert error.code == "invalid_protocol_version"


@pytest.mark.parametrize("payload", [None, b"{}", 1, {}])
def test_from_json_requires_text(payload: object) -> None:
    assert _error(FederatedRoundRequirement.from_json, payload).code == "invalid_json"


# --- digest binding ---------------------------------------------------------


def test_verify_round_requirement_accepts_the_bound_record() -> None:
    requirement = _requirement()
    manifest = synthetic_round_manifest(
        capability_requirements_digest=requirement.digest
    )
    trusted = verify_round_manifest(manifest.to_json(), expected_digest=manifest.digest)
    verified = verify_round_requirement(
        requirement.to_json(),
        expected_digest=trusted.capability_requirements_digest,
    )
    assert verified == requirement


def test_verify_round_requirement_refuses_another_record() -> None:
    requirement = _requirement()
    manifest = synthetic_round_manifest(
        capability_requirements_digest=requirement.digest
    )
    weaker = _requirement(resource_class=FederatedResourceClass.SMALL)
    error = _error(
        verify_round_requirement,
        weaker.to_json(),
        expected_digest=manifest.capability_requirements_digest,
    )
    assert error.code == "digest_mismatch"
    assert requirement.digest not in str(error)
    assert weaker.digest not in str(error)


@pytest.mark.parametrize(
    "digest", [None, "", "sha256:" + "A" * 64, "sha256:" + "a" * 63, "md5:" + "a" * 32]
)
def test_verify_round_requirement_needs_a_digest_reference(digest: object) -> None:
    error = _error(
        verify_round_requirement, _requirement().to_json(), expected_digest=digest
    )
    assert error.code == "invalid_digest"


def test_manifest_digest_covers_the_requirement_binding() -> None:
    first = synthetic_round_manifest(
        capability_requirements_digest=_requirement().digest
    )
    second = synthetic_round_manifest(
        capability_requirements_digest=_requirement(
            resource_class=FederatedResourceClass.LARGE
        ).digest
    )
    assert first.digest != second.digest


def test_check_with_manifest_binds_the_report() -> None:
    requirement = _requirement()
    manifest = synthetic_round_manifest(
        capability_requirements_digest=requirement.digest
    )
    report = check_federated_compatibility(
        requirement, _capabilities(), manifest=manifest
    )
    assert report.ok
    assert report.requirement_digest == requirement.digest
    assert report.round_manifest_digest == manifest.digest
    assert [item.field for item in report.findings][-1] == "example_count_band"
    assert (
        _outcome(report, "example_count_band") is Reason.EXAMPLE_COUNT_BAND_SUFFICIENT
    )


def test_check_refuses_a_requirement_the_manifest_does_not_bind() -> None:
    manifest = synthetic_round_manifest()
    error = _error(
        check_federated_compatibility,
        _requirement(),
        _capabilities(),
        manifest=manifest,
    )
    assert error.code == "requirement_not_bound"
    assert manifest.capability_requirements_digest not in str(error)


def test_check_without_manifest_skips_the_cohort_band() -> None:
    report = check_federated_compatibility(_requirement(), _capabilities())
    assert report.round_manifest_digest is None
    assert "example_count_band" not in {item.field for item in report.findings}


def test_band_below_the_cohort_minimum_is_incompatible() -> None:
    requirement = _requirement()
    manifest = synthetic_round_manifest(
        capability_requirements_digest=requirement.digest
    )
    report = check_federated_compatibility(
        requirement,
        _capabilities(example_count_band=FederatedExampleCountBand.BELOW_100),
        manifest=manifest,
    )
    assert report.verdict is Verdict.INCOMPATIBLE
    assert report.incompatible_fields == ("example_count_band",)


# --- comparison table -------------------------------------------------------


def test_exact_match_is_compatible_without_informational_findings() -> None:
    report = check_federated_compatibility(_requirement(), _capabilities())
    assert report.verdict is Verdict.COMPATIBLE
    assert report.ok is True
    assert report.additional_fields == ()
    assert [item.field for item in report.findings] == list(
        FEDERATED_REQUIREMENT_FIELDS[:-1]
    )


@pytest.mark.parametrize(
    ("requirement", "capabilities", "field", "reason"),
    [
        (
            {"protocol_version": "v2"},
            {"protocol_versions": ("v1",)},
            "protocol_version",
            Reason.PROTOCOL_VERSION_UNSUPPORTED,
        ),
        (
            {"protocol_version": "v2"},
            {"protocol_versions": ("v1", "v2", "v3")},
            "protocol_version",
            Reason.PROTOCOL_VERSION_SUPPORTED,
        ),
        (
            {},
            {"mechanisms": BASE_MECHANISMS, "privacy_limits": _no_limits()},
            "mechanisms",
            Reason.MECHANISM_UNSUPPORTED,
        ),
        (
            {"mechanisms": BASE_MECHANISMS},
            {},
            "privacy_limits",
            Reason.PRIVACY_LIMITS_NOT_COVERED,
        ),
        (
            {"mechanisms": (*BASE_MECHANISMS, FederatedMechanism.L2_UPDATE_CLIPPING)},
            {},
            "privacy_limits",
            Reason.PRIVACY_LIMITS_NOT_COVERED,
        ),
        (
            {"mechanisms": (*BASE_MECHANISMS, FederatedMechanism.L2_UPDATE_CLIPPING)},
            {
                "privacy_limits": _limits(
                    requires_dp_noise=False, max_epsilon=None, max_delta=None
                )
            },
            "privacy_limits",
            Reason.PRIVACY_LIMITS_COVERED,
        ),
        (
            {"mechanisms": BASE_MECHANISMS},
            {"privacy_limits": _no_limits()},
            "privacy_limits",
            Reason.PRIVACY_LIMITS_COVERED,
        ),
        (
            {"training_backends": (FederatedTrainingBackend.MLX,)},
            {},
            "training_backends",
            Reason.TRAINING_BACKEND_UNSUPPORTED,
        ),
        (
            {
                "training_backends": (
                    FederatedTrainingBackend.MLX,
                    FederatedTrainingBackend.TORCH,
                )
            },
            {},
            "training_backends",
            Reason.TRAINING_BACKEND_SUPPORTED,
        ),
        (
            {"resource_class": FederatedResourceClass.LARGE},
            {"resource_class": FederatedResourceClass.MEDIUM},
            "resource_class",
            Reason.RESOURCE_CLASS_INSUFFICIENT,
        ),
        (
            {"resource_class": FederatedResourceClass.SMALL},
            {"resource_class": FederatedResourceClass.SMALL},
            "resource_class",
            Reason.RESOURCE_CLASS_SUFFICIENT,
        ),
    ],
)
def test_field_comparison_table(
    requirement: dict[str, Any],
    capabilities: dict[str, Any],
    field: str,
    reason: Reason,
) -> None:
    report = check_federated_compatibility(
        _requirement(**requirement), _capabilities(**capabilities)
    )
    assert _outcome(report, field) is reason
    expected = FederatedRequirementFinding(field, reason).verdict
    assert report.verdict is expected
    if expected is Verdict.INCOMPATIBLE:
        assert report.incompatible_fields == (field,)
        assert field not in report.additional_fields


def test_adapter_format_mismatch_is_incompatible() -> None:
    # #5857 defines one adapter format today, so a mismatch is driven through
    # an envelope whose adapter list is emptied after validation; the check
    # must still fail closed instead of assuming the format.
    capabilities = _capabilities()
    object.__setattr__(capabilities, "adapter_formats", ())
    report = check_federated_compatibility(_requirement(), capabilities)
    assert _outcome(report, "adapter_format") is Reason.ADAPTER_FORMAT_UNSUPPORTED
    assert report.verdict is Verdict.INCOMPATIBLE
    assert report.incompatible_fields == ("adapter_format",)


@pytest.mark.parametrize(
    ("policy", "offered", "reason", "additional"),
    [
        (
            FederatedKernelRequirement.REQUIRED,
            True,
            Reason.DETERMINISTIC_KERNELS_SATISFIED,
            False,
        ),
        (
            FederatedKernelRequirement.REQUIRED,
            False,
            Reason.DETERMINISTIC_KERNELS_MISSING,
            False,
        ),
        (
            FederatedKernelRequirement.PREFERRED,
            True,
            Reason.DETERMINISTIC_KERNELS_SATISFIED,
            False,
        ),
        (
            FederatedKernelRequirement.PREFERRED,
            False,
            Reason.DETERMINISTIC_KERNELS_PREFERRED,
            False,
        ),
        (
            FederatedKernelRequirement.NOT_REQUIRED,
            True,
            Reason.DETERMINISTIC_KERNELS_SATISFIED,
            True,
        ),
        (
            FederatedKernelRequirement.NOT_REQUIRED,
            False,
            Reason.DETERMINISTIC_KERNELS_SATISFIED,
            False,
        ),
    ],
)
def test_deterministic_kernel_table(
    policy: FederatedKernelRequirement,
    offered: bool,
    reason: Reason,
    additional: bool,
) -> None:
    report = check_federated_compatibility(
        _requirement(deterministic_kernels=policy),
        _capabilities(deterministic_kernels=offered),
    )
    assert _outcome(report, "deterministic_kernels") is reason
    assert ("deterministic_kernels" in report.additional_fields) is additional
    assert (
        report.verdict
        is FederatedRequirementFinding("deterministic_kernels", reason).verdict
    )


def test_preferred_kernels_are_the_only_review_path() -> None:
    report = check_federated_compatibility(
        _requirement(deterministic_kernels=FederatedKernelRequirement.PREFERRED),
        _capabilities(deterministic_kernels=False),
    )
    assert report.verdict is Verdict.REVIEW_REQUIRED
    assert report.ok is False
    assert report.review_fields == ("deterministic_kernels",)
    assert report.incompatible_fields == ()


def test_superset_client_is_compatible_with_informational_findings() -> None:
    capabilities = _capabilities(
        protocol_versions=("v1", "v2"),
        mechanisms=tuple(FederatedMechanism),
        training_backends=(
            FederatedTrainingBackend.MLX,
            FederatedTrainingBackend.TORCH,
        ),
        resource_class=FederatedResourceClass.XLARGE,
        deterministic_kernels=True,
    )
    report = check_federated_compatibility(
        _requirement(mechanisms=BASE_MECHANISMS), capabilities
    )
    # The client requires clipping and noise the round does not use, so pair
    # it with a client that does not: only the superset differences remain.
    assert report.incompatible_fields == ("privacy_limits",)
    relaxed = check_federated_compatibility(
        _requirement(mechanisms=BASE_MECHANISMS),
        _capabilities(
            protocol_versions=("v1", "v2"),
            mechanisms=tuple(FederatedMechanism),
            training_backends=(
                FederatedTrainingBackend.MLX,
                FederatedTrainingBackend.TORCH,
            ),
            resource_class=FederatedResourceClass.XLARGE,
            deterministic_kernels=True,
            privacy_limits=_no_limits(),
        ),
    )
    assert relaxed.verdict is Verdict.COMPATIBLE
    assert relaxed.ok is True
    assert relaxed.review_fields == ()
    assert relaxed.additional_fields == (
        "protocol_version",
        "mechanisms",
        "training_backends",
        "resource_class",
        "deterministic_kernels",
    )
    for item in relaxed.findings:
        if item.informational:
            assert item.reason is Reason.ADDITIONAL_CAPABILITY
            assert item.verdict is Verdict.COMPATIBLE


def test_unmet_fields_never_report_additional_capabilities() -> None:
    report = check_federated_compatibility(
        _requirement(
            protocol_version="v3", resource_class=FederatedResourceClass.XLARGE
        ),
        _capabilities(protocol_versions=("v1", "v2")),
    )
    assert report.incompatible_fields == ("protocol_version", "resource_class")
    assert report.additional_fields == ()


def test_mixed_report_lists_every_failure_in_field_order() -> None:
    report = check_federated_compatibility(
        _requirement(
            protocol_version="v2",
            training_backends=(FederatedTrainingBackend.COREML,),
            resource_class=FederatedResourceClass.XLARGE,
            deterministic_kernels=FederatedKernelRequirement.REQUIRED,
        ),
        _capabilities(),
    )
    assert report.verdict is Verdict.INCOMPATIBLE
    assert report.incompatible_fields == (
        "protocol_version",
        "training_backends",
        "resource_class",
        "deterministic_kernels",
    )


def test_check_rejects_wrong_argument_types() -> None:
    requirement = _requirement()
    capabilities = _capabilities()
    with pytest.raises(TypeError):
        check_federated_compatibility(requirement.to_dict(), capabilities)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_federated_compatibility(requirement, capabilities.to_dict())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_federated_compatibility(
            requirement,
            capabilities,
            manifest=synthetic_round_manifest().to_dict(),  # type: ignore[arg-type]
        )


# --- report -----------------------------------------------------------------


def _mixed_requirement() -> FederatedRoundRequirement:
    return _requirement(
        resource_class=FederatedResourceClass.LARGE,
        deterministic_kernels=FederatedKernelRequirement.PREFERRED,
    )


def _mixed_report() -> FederatedRequirementReport:
    # Unbound on purpose: the golden must not depend on the manifest fixture.
    return check_federated_compatibility(
        _mixed_requirement(), _capabilities(protocol_versions=("v1", "v2"))
    )


def _bound_report() -> FederatedRequirementReport:
    requirement = _mixed_requirement()
    manifest = synthetic_round_manifest(
        capability_requirements_digest=requirement.digest
    )
    return check_federated_compatibility(
        requirement,
        _capabilities(protocol_versions=("v1", "v2")),
        manifest=manifest,
    )


def test_report_json_is_byte_stable_and_pinned() -> None:
    report = _mixed_report()
    text = report.to_json()
    assert text == _mixed_report().to_json()
    assert text.endswith("}\n")
    assert list(json.loads(text)) == sorted(report.to_dict())
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == _GOLDEN_REPORT_SHA256


def test_report_keys_are_closed_and_value_free() -> None:
    report = _bound_report()
    assert set(report.to_dict()) == {
        "schema_version",
        "requirement_digest",
        "round_manifest_digest",
        "verdict",
        "findings",
        "incompatible_fields",
        "review_fields",
        "additional_fields",
    }
    for item in report.to_dict()["findings"]:
        assert set(item) == {"field", "reason"}


def test_report_never_echoes_declared_values() -> None:
    report = check_federated_compatibility(
        _requirement(), _capabilities(protocol_versions=("v1", "v9999"))
    )
    text = report.to_json()
    assert "v9999" not in text
    assert "medium" not in text
    assert "torch" not in text


def _findings(report: FederatedRequirementReport) -> list[FederatedRequirementFinding]:
    return list(report.findings)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda items: items.pop(0),
        lambda items: items.reverse(),
        lambda items: items.append(items[0]),
        lambda items: items.insert(
            0,
            FederatedRequirementFinding(
                "protocol_version", Reason.ADDITIONAL_CAPABILITY
            ),
        ),
        lambda items: items.append(
            FederatedRequirementFinding(
                "example_count_band", Reason.EXAMPLE_COUNT_BAND_SUFFICIENT
            )
        ),
    ],
)
def test_report_rejects_incomplete_or_disordered_findings(mutate: Any) -> None:
    report = check_federated_compatibility(_requirement(), _capabilities())
    items = _findings(report)
    mutate(items)
    error = _error(
        FederatedRequirementReport,
        requirement_digest=report.requirement_digest,
        findings=tuple(items),
    )
    assert error.code == "invalid_report"


def test_report_rejects_additional_capability_on_an_unmet_field() -> None:
    report = check_federated_compatibility(
        _requirement(protocol_version="v2"), _capabilities()
    )
    items = _findings(report)
    items.insert(
        1, FederatedRequirementFinding("protocol_version", Reason.ADDITIONAL_CAPABILITY)
    )
    error = _error(
        FederatedRequirementReport,
        requirement_digest=report.requirement_digest,
        findings=tuple(items),
    )
    assert error.code == "invalid_report"


def test_report_needs_the_band_exactly_when_bound_to_a_manifest() -> None:
    unbound = check_federated_compatibility(_requirement(), _capabilities())
    error = _error(
        FederatedRequirementReport,
        requirement_digest=unbound.requirement_digest,
        findings=unbound.findings,
        round_manifest_digest="sha256:" + "d" * 64,
    )
    assert error.code == "invalid_report"
    bound = _bound_report()
    error = _error(
        FederatedRequirementReport,
        requirement_digest=bound.requirement_digest,
        findings=bound.findings,
    )
    assert error.code == "invalid_report"


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"requirement_digest": "sha256:" + "z" * 64}, "invalid_report"),
        ({"requirement_digest": None}, "invalid_report"),
        ({"findings": []}, "invalid_report"),
        ({"findings": ({"field": "protocol_version"},)}, "invalid_report"),
        (
            {"schema_version": "openmed.training.federated_compatibility.v0"},
            "unsupported_schema",
        ),
    ],
)
def test_report_rejects_malformed_records(changes: dict[str, Any], code: str) -> None:
    report = check_federated_compatibility(_requirement(), _capabilities())
    values: dict[str, Any] = {
        "requirement_digest": report.requirement_digest,
        "findings": report.findings,
    }
    values.update(changes)
    assert _error(FederatedRequirementReport, **values).code == code


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("site_id", Reason.PROTOCOL_VERSION_SUPPORTED),
        (None, Reason.PROTOCOL_VERSION_SUPPORTED),
        ("protocol_version", "protocol_version_supported"),
        ("protocol_version", Reason.RESOURCE_CLASS_SUFFICIENT),
        ("privacy_limits", Reason.ADDITIONAL_CAPABILITY),
        ("example_count_band", Reason.ADDITIONAL_CAPABILITY),
    ],
)
def test_finding_rejects_unknown_or_mismatched_pairs(
    field: object, reason: object
) -> None:
    error = _error(FederatedRequirementFinding, field, reason)
    assert error.code == "invalid_finding"


# --- privacy, determinism and wiring ----------------------------------------


def test_check_is_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "socket", _cannot_reach_network)
    monkeypatch.setattr(socket, "create_connection", _cannot_reach_network)
    report = check_federated_compatibility(_requirement(), _capabilities())
    assert report.ok is True


def test_error_is_rooted_and_keeps_its_code_when_pickled() -> None:
    assert issubclass(FederatedRequirementError, ValueError)
    assert issubclass(FederatedRequirementError, OpenMedError)
    error = _error(_requirement, protocol_version="v0")
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is FederatedRequirementError
    assert restored.code == "invalid_protocol_version"
    assert str(restored) == str(error)


def test_module_declares_the_experimental_marker() -> None:
    path = Path(compat_module.__file__)
    assert read_module_stability(path) == {
        "level": "experimental",
        "feature": "private_learning",
        "ga_target": "7.0",
    }


def test_module_all_is_complete() -> None:
    assert set(compat_module.__all__) == {
        "FEDERATED_COMPATIBILITY_SCHEMA_VERSION",
        "FEDERATED_REQUIREMENT_ERROR_CODES",
        "FEDERATED_REQUIREMENT_FIELDS",
        "FEDERATED_REQUIREMENT_REASON_CODES",
        "FederatedKernelRequirement",
        "FederatedRequirementError",
        "FederatedRequirementFinding",
        "FederatedRequirementReasonCode",
        "FederatedRequirementReport",
        "FederatedRequirementVerdict",
        "FederatedRoundRequirement",
        "check_federated_compatibility",
        "verify_round_requirement",
    }
    for name in compat_module.__all__:
        assert hasattr(compat_module, name)


def test_preflight_is_not_reexported_from_openmed_training() -> None:
    for name in compat_module.__all__:
        assert name not in training.__all__
    for name in ("FederatedRoundRequirement", "FederatedClientCapabilityEnvelope"):
        with pytest.raises(AttributeError):
            getattr(training, name)


def test_capability_enums_come_from_the_v42_envelope() -> None:
    # One client capability contract: the preflight defines no envelope or
    # enum of its own and compares the #5857 envelope directly.
    assert not hasattr(compat_module, "FederatedClientCapabilityEnvelope")
    assert not hasattr(compat_module, "FederatedSecureAggregationMode")
    requirement = _requirement()
    assert type(requirement.training_backends[0]) is FederatedTrainingBackend
    assert type(requirement.resource_class) is FederatedResourceClass
    assert type(requirement.adapter_format) is FederatedAdapterFormat
