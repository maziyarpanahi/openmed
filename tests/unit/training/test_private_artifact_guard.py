"""Tests for the value-free private-training artifact guard."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import warnings
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated.aggregate_commitment import AggregateCommitment
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.fixed_point import FixedPointCodec
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
)
from openmed.training.federated.secure_shares import SecureAggregationParameters
from openmed.training.federated_contribution_floors import (
    FederatedContributionFloorPolicy,
    seal_federated_contribution,
)
from openmed.training.federated_holdout_split import (
    HoldoutPatientCountBand,
    SiteHoldoutEvidence,
)
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedPrivacyMechanism,
    build_federated_metric_envelope,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schedule import (
    FEDERATED_SCHEDULE_V2_SCHEMA_VERSION,
    FederatedRoundSchedule,
)
from openmed.training.federated_status import build_federated_round_status
from openmed.training.federated_update_metadata import (
    FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdatePolicy,
)
from openmed.training.private_artifact_guard import (
    _ARTIFACT_EXPERIMENTAL_KINDS,
    FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION,
    PRIVATE_ARTIFACT_FINDING_CODES,
    PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION,
    PrivateArtifactAuditReport,
    PrivateArtifactCatalog,
    PrivateArtifactFinding,
    PrivateArtifactGuardError,
    PrivateArtifactGuardLimits,
    audit_private_artifact,
    audit_private_artifacts,
    build_federated_update_compatibility,
    build_private_evidence_bundle,
    classify_forbidden_key,
    private_artifact_digest,
    require_clean_private_artifact,
)
from openmed.training.private_training_schemas import (
    EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_REGISTRATIONS,
    build_schema,
)
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.private_learning_forbidden import (
    FORBIDDEN_FIELD_CASES,
    ForbiddenFieldCase,
)

_MODEL = "sha256:" + "a" * 64
_UPDATE = "sha256:" + "b" * 64
_START = datetime(2026, 9, 1, tzinfo=timezone.utc)
_POLICY = FederatedUpdatePolicy(
    model_digest=_MODEL,
    parameters=(
        FederatedParameterMetadata("adapter.lora_A.weight", (2, 3), "float32"),
    ),
    max_total_elements=6,
)
_MARKERS = tuple(case.marker for case in FORBIDDEN_FIELD_CASES if case.marker)
# Built at run time so no credential-shaped literal is committed.
_SYNTHETIC_TOKEN = "hf_" + "Q7mZ" * 8


def _lifecycle() -> dict[str, Any]:
    return FederatedRoundLifecycle(state=FederatedRoundState.PLANNED).to_dict()


def _schedule() -> dict[str, Any]:
    return FederatedRoundSchedule(
        enrollment_starts_at=_START,
        update_submission_starts_at=_START + timedelta(hours=1),
        aggregation_starts_at=_START + timedelta(hours=2),
        evaluation_starts_at=_START + timedelta(hours=3),
        finishes_at=_START + timedelta(hours=4),
    ).to_dict()


def _status() -> dict[str, Any]:
    return build_federated_round_status(
        state=FederatedRoundState.COLLECTING,
        participant_count=10,
        completed_participant_count=6,
        required_quorum=5,
        aggregate_digest_refs=(_MODEL,),
    ).to_dict()


def _update() -> dict[str, Any]:
    payload = {
        "schema_version": FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
        "model_digest": _MODEL,
        "adapter_format": "dense",
        "parameters": [
            {"name": "adapter.lora_A.weight", "shape": [2, 3], "dtype": "float32"}
        ],
        "total_elements": 6,
        "update_digest": _UPDATE,
        "clipped": True,
    }
    return FederatedUpdateMetadata.from_dict(payload, policy=_POLICY).to_dict()


def _metric() -> dict[str, Any]:
    return build_federated_metric_envelope(
        metric_id="safe_completion_rate",
        metric_kind=FederatedMetricKind.RATE,
        aggregate_value=0.82,
        clipping_lower_bound=0.0,
        clipping_upper_bound=1.0,
        privacy_mechanism=FederatedPrivacyMechanism.THRESHOLD_ONLY,
        privacy_mechanism_version="v1",
        participant_count=12,
    ).to_dict()


def _schedule_v2() -> dict[str, Any]:
    return FederatedRoundSchedule(
        enrollment_starts_at=_START,
        update_submission_starts_at=_START + timedelta(hours=1),
        aggregation_starts_at=_START + timedelta(hours=2),
        evaluation_starts_at=_START + timedelta(hours=3),
        finishes_at=_START + timedelta(hours=4),
        schema_version=FEDERATED_SCHEDULE_V2_SCHEMA_VERSION,
        max_clock_skew_seconds=60,
    ).to_dict()


def _contribution() -> dict[str, Any]:
    return seal_federated_contribution(
        FederatedContributionFloorPolicy(),
        update_digest=_UPDATE,
        local_examples=300,
        local_steps=10,
        effective_batch_size=40,
    ).to_dict()


def _manifest() -> dict[str, Any]:
    return synthetic_round_manifest().to_dict()


def _capabilities() -> dict[str, Any]:
    return FederatedClientCapabilities(
        protocol_versions=("v1",),
        mechanisms=tuple(FederatedMechanism),
        training_backends=(FederatedTrainingBackend.TORCH,),
        adapter_formats=(FederatedAdapterFormat.DENSE,),
        resource_class=FederatedResourceClass.MEDIUM,
        deterministic_kernels=True,
        example_count_band=FederatedExampleCountBand.FROM_1000_TO_9999,
        privacy_limits=FederatedPrivacyLimits(
            minimum_group_size=10, requires_clipping=True, requires_dp_noise=False
        ),
    ).to_dict()


def _profile() -> dict[str, Any]:
    return DEFAULT_FEDERATED_PROTOCOL_PROFILE.to_dict()


_PARAMETERS = SecureAggregationParameters(
    round_id=_MODEL, modulus_bits=32, vector_length=6, threshold=2, max_participants=8
)


def _parameters() -> dict[str, Any]:
    return _PARAMETERS.to_dict()


def _commitment() -> dict[str, Any]:
    return AggregateCommitment(
        parameters_digest=_PARAMETERS.digest,
        roster_digest=_UPDATE,
        aggregate_digest=_MODEL,
        roster_size=8,
        accepted_count=6,
        merkle_root=_UPDATE,
    ).to_dict()


def _codec() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        codec = FixedPointCodec.for_parameters(
            _PARAMETERS,
            layout=(
                FederatedParameterMetadata("adapter.lora_A.weight", (2, 3), "float32"),
            ),
            fractional_bits=8,
            coordinate_bound=1.0,
            clipping_norm=1.0,
        )
    return codec.to_dict()


def _holdout() -> dict[str, Any]:
    return SiteHoldoutEvidence(
        commitment_digest=_MODEL,
        holdout_patient_count_band=HoldoutPatientCountBand.HUNDREDS,
        train_patient_count_band=HoldoutPatientCountBand.THOUSANDS,
    ).to_dict()


def _compatibility() -> dict[str, Any]:
    metadata = FederatedUpdateMetadata.from_dict(_update(), policy=_POLICY)
    return build_federated_update_compatibility(metadata, metadata)


def _evidence() -> dict[str, Any]:
    return build_private_evidence_bundle(
        [
            ("federated_round_lifecycle", _lifecycle()),
            ("federated_round_schedule", _schedule()),
            ("federated_round_status", _status()),
            ("federated_update_metadata", _update()),
            ("federated_aggregate_metric", _metric()),
            ("federated_update_compatibility", _compatibility()),
        ]
    )


CLEAN: dict[str, Callable[[], dict[str, Any]]] = {
    "federated_round_lifecycle": _lifecycle,
    "federated_round_schedule": _schedule,
    "federated_round_status": _status,
    "federated_update_metadata": _update,
    "federated_aggregate_metric": _metric,
    "federated_update_compatibility": _compatibility,
    "private_training_evidence_bundle": _evidence,
    # Experimental kinds that describe artifacts rather than protocol messages.
    "federated_round_schedule_v2": _schedule_v2,
    "federated_contribution_declaration": _contribution,
    "federated_round_manifest": _manifest,
    "federated_client_capabilities": _capabilities,
    "federated_protocol_profile": _profile,
    "federated_secure_aggregation_parameters": _parameters,
    "federated_aggregate_commitment": _commitment,
    "federated_fixed_point_codec": _codec,
    "federated_holdout_evidence": _holdout,
}

# (artifact kind, path to the object that receives an injected field)
INJECTION_SITES: dict[str, tuple[str, tuple[str | int, ...]]] = {
    "lifecycle": ("federated_round_lifecycle", ()),
    "schedule": ("federated_round_schedule", ()),
    "schedule-boundaries": ("federated_round_schedule", ("boundaries",)),
    "status": ("federated_round_status", ()),
    "update": ("federated_update_metadata", ()),
    "update-parameter": ("federated_update_metadata", ("parameters", 0)),
    "metric": ("federated_aggregate_metric", ()),
    "compatibility": ("federated_update_compatibility", ()),
    "evidence": ("private_training_evidence_bundle", ()),
    "evidence-member": ("private_training_evidence_bundle", ("members", 2)),
    "evidence-artifact": (
        "private_training_evidence_bundle",
        ("members", 3, "artifact", "parameters", 0),
    ),
    "schedule-v2": ("federated_round_schedule_v2", ()),
    "contribution": ("federated_contribution_declaration", ()),
    "manifest": ("federated_round_manifest", ()),
    "manifest-privacy": ("federated_round_manifest", ("privacy",)),
    "capabilities": ("federated_client_capabilities", ()),
    "capabilities-limits": ("federated_client_capabilities", ("privacy_limits",)),
    "profile": ("federated_protocol_profile", ()),
    "parameters": ("federated_secure_aggregation_parameters", ()),
    "commitment": ("federated_aggregate_commitment", ()),
    "codec": ("federated_fixed_point_codec", ()),
    "codec-layout": ("federated_fixed_point_codec", ("layout", 0)),
    "holdout": ("federated_holdout_evidence", ()),
}


def _target(payload: Any, path: tuple[str | int, ...]) -> Any:
    for key in path:
        payload = payload[key]
    return payload


def _pointer(path: tuple[str | int, ...], field: str) -> str:
    return "".join(f"/{part}" for part in (*path, field))


def _assert_value_free(*surfaces: str) -> None:
    for surface in surfaces:
        for marker in _MARKERS:
            assert marker not in surface
        assert _SYNTHETIC_TOKEN not in surface


def _surfaces(report: PrivateArtifactAuditReport) -> tuple[str, ...]:
    return (report.to_json(), repr(report), str(report.to_dict()))


# --- Clean artifacts --------------------------------------------------------


def test_default_catalog_reuses_the_private_training_schema_catalog() -> None:
    catalog = PrivateArtifactCatalog.default()
    assert catalog.kinds == tuple(sorted(CLEAN))
    assert len(PRIVATE_TRAINING_SCHEMA_BUILDERS) == 5
    assert _ARTIFACT_EXPERIMENTAL_KINDS <= set(
        EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS
    )
    for kind in (*PRIVATE_TRAINING_SCHEMA_BUILDERS, *_ARTIFACT_EXPERIMENTAL_KINDS):
        assert catalog.schema(kind) == build_schema(kind)
        assert (PRIVATE_TRAINING_SCHEMA_REGISTRATIONS[kind].stability == "stable") is (
            kind in PRIVATE_TRAINING_SCHEMA_BUILDERS
        )
    assert catalog.digest == PrivateArtifactCatalog.default().digest
    assert catalog.digest.startswith("sha256:")


@pytest.mark.parametrize(
    "kind",
    sorted(
        set(EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS)
        - _ARTIFACT_EXPERIMENTAL_KINDS
    ),
)
def test_protocol_message_kinds_stay_out_of_the_default_catalog(kind: str) -> None:
    version = PRIVATE_TRAINING_SCHEMA_REGISTRATIONS[kind].declared_version
    record = {"schema_version": version, "participant_id": "placeholder-client"}

    assert kind not in PrivateArtifactCatalog.default().kinds
    report = audit_private_artifact(record)
    assert not report.passed
    assert {"unknown_artifact_kind", "forbidden_client_id"} <= set(report.codes)
    with pytest.raises(PrivateArtifactGuardError):
        build_private_evidence_bundle([(kind, record)])


@pytest.mark.parametrize("kind", sorted(CLEAN))
def test_clean_examples_pass_deterministically(kind: str, tmp_path: Path) -> None:
    payload = CLEAN[kind]()
    first = audit_private_artifact(payload)
    second = audit_private_artifact(copy.deepcopy(payload), kind=kind)
    assert first.passed and second.passed
    assert first.findings == ()
    assert first.artifact_kinds == (kind,)
    assert first.to_json() == second.to_json()
    assert first.artifact_digest == private_artifact_digest(payload)
    assert first.schema_version == PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION

    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    from_file = audit_private_artifact(path)
    assert from_file.passed
    assert from_file.artifact_format == "json"
    assert from_file.artifact_kinds == (kind,)


def test_clean_jsonl_with_mixed_kinds_passes(tmp_path: Path) -> None:
    lines = [json.dumps(CLEAN[kind]()) for kind in sorted(CLEAN)]
    path = tmp_path / "round.jsonl"
    path.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
    report = audit_private_artifact(path)
    assert report.passed
    assert report.artifact_format == "jsonl"
    assert report.record_count == len(CLEAN)
    assert report.artifact_kinds == tuple(sorted(CLEAN))


def test_compatibility_record_compares_schema_fingerprints() -> None:
    record = _compatibility()
    assert record["schema_version"] == FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION
    assert record["compatible"] is True
    other_policy = FederatedUpdatePolicy(
        model_digest=_MODEL,
        parameters=(
            FederatedParameterMetadata("adapter.lora_B.weight", (2, 3), "float32"),
        ),
        max_total_elements=6,
    )
    other_payload = _update()
    other_payload["parameters"] = [
        {"name": "adapter.lora_B.weight", "shape": [2, 3], "dtype": "float32"}
    ]
    other = FederatedUpdateMetadata.from_dict(other_payload, policy=other_policy)
    expected = FederatedUpdateMetadata.from_dict(_update(), policy=_POLICY)
    mismatch = build_federated_update_compatibility(expected, other)
    assert mismatch["compatible"] is False
    assert audit_private_artifact(mismatch).passed


# --- The shared forbidden-field catalog -------------------------------------


@pytest.mark.parametrize("case", FORBIDDEN_FIELD_CASES, ids=lambda c: c.reason_code)
@pytest.mark.parametrize("site", INJECTION_SITES, ids=str)
def test_each_shared_forbidden_field_is_detected_value_free(
    site: str, case: ForbiddenFieldCase
) -> None:
    kind, path = INJECTION_SITES[site]
    payload = CLEAN[kind]()
    _target(payload, path)[case.field] = copy.deepcopy(case.value)

    report = audit_private_artifact(payload)

    assert not report.passed
    located = {(finding.pointer, finding.code) for finding in report.findings}
    assert (_pointer(path, case.field), case.reason_code) in located
    assert all(
        finding.code in PRIVATE_ARTIFACT_FINDING_CODES for finding in report.findings
    )
    _assert_value_free(*_surfaces(report))
    with pytest.raises(PrivateArtifactGuardError) as error:
        require_clean_private_artifact(payload)
    assert case.reason_code in str(error.value)
    _assert_value_free(str(error.value), repr(error.value))


def test_shared_reason_codes_are_guard_codes() -> None:
    for case in FORBIDDEN_FIELD_CASES:
        assert PRIVATE_ARTIFACT_FINDING_CODES[case.reason_code] == "forbidden_data"
        assert classify_forbidden_key(case.field) == case.reason_code


def test_catalog_field_names_are_never_classified_as_forbidden() -> None:
    catalog = PrivateArtifactCatalog.default()
    names: set[str] = set()

    def collect(node: Any) -> None:
        if isinstance(node, dict):
            names.update(node.get("properties", {}))
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)

    for kind in catalog.kinds:
        collect(catalog.schema(kind))
    assert names
    assert {name for name in names if classify_forbidden_key(name)} == set()


# --- Independent detection --------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("hospital_site_id", "placeholder-site", "forbidden_site_id"),
        ("clientId", "placeholder-client", "forbidden_client_id"),
        ("num_patients", 7, "forbidden_patient_count"),
        ("site_metrics", {"placeholder_metric": 1}, "forbidden_local_metric"),
        ("lora_weights", [1, 2], "forbidden_tensor"),
        ("per_example_grads", [1, 2], "forbidden_gradient"),
        ("training_examples", [], "forbidden_example"),
        ("record_ids", [1, 2], "forbidden_example_id"),
        ("per_record_values", [0, 1], "forbidden_per_record_value"),
        ("output-path", "placeholder", "forbidden_path"),
        ("callback_url", "placeholder", "forbidden_endpoint"),
        ("api_key", "placeholder", "forbidden_credential"),
        ("raw_text", "placeholder", "forbidden_raw_text"),
        ("input_ids", [1, 2], "forbidden_tokens"),
        ("debug_message", "placeholder", "forbidden_message"),
        ("opaque_extension", {"nested": {"deeper": 1}}, "unknown_nested_payload"),
        ("opaque_flag", True, "unknown_field"),
    ],
)
def test_forbidden_categories_are_detected_by_field_name(
    field: str, value: Any, code: str
) -> None:
    payload = _metric()
    payload[field] = value
    report = audit_private_artifact(payload)
    assert code in report.codes
    assert all(finding.pointer.startswith("/") for finding in report.findings)


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("https://placeholder.invalid/endpoint", "forbidden_endpoint"),
        ("placeholder.user@placeholder.invalid", "forbidden_endpoint"),
        ("192.0.2.10:8443", "forbidden_endpoint"),
        ("/placeholder/path", "forbidden_path"),
        ("C:\\placeholder\\path", "forbidden_path"),
        ("runs/placeholder/update.bin", "forbidden_path"),
        ("placeholder free-form message", "forbidden_raw_text"),
    ],
)
def test_values_smuggled_into_allowed_fields_are_classified(
    value: str, code: str
) -> None:
    payload = _update()
    payload["model_digest"] = value
    report = audit_private_artifact(payload)
    assert ("/model_digest", code) in {(f.pointer, f.code) for f in report.findings}
    _assert_value_free(*_surfaces(report))
    assert value not in report.to_json()


def test_credentials_are_detected_by_value_without_echoing_them() -> None:
    payload = _update()
    payload["update_digest"] = _SYNTHETIC_TOKEN
    payload["opaque"] = {"header": "Authorization: Bearer " + "Z9" * 12}
    report = audit_private_artifact(payload)
    located = {(finding.pointer, finding.code) for finding in report.findings}
    assert ("/update_digest", "forbidden_credential") in located
    assert ("/*3/*0", "forbidden_credential") in located
    _assert_value_free(*_surfaces(report))


def test_tensors_are_detected_by_shape_under_innocuous_names() -> None:
    payload = _metric()
    payload["opaque"] = {"values": [[0.1, 0.2], [0.3, 0.4]]}
    report = audit_private_artifact(payload)
    assert "forbidden_tensor" in report.codes
    assert "unknown_nested_payload" in report.codes


def test_unknown_keys_are_redacted_by_ordinal() -> None:
    payload = _lifecycle()
    payload["placeholder free-form message"] = 1
    payload["zz-placeholder-site-id-zz"] = {"client_id": 1}
    report = audit_private_artifact(payload)
    pointers = {finding.pointer for finding in report.findings}
    assert pointers == {"/*0", "/*3", "/*3/client_id"}
    _assert_value_free(*_surfaces(report))


# --- Structure ---------------------------------------------------------------


def test_value_types_and_bad_enums_are_reported() -> None:
    payload = _update()
    payload["clipped"] = "yes"
    payload["adapter_format"] = "sparse"
    payload["parameters"][0]["shape"] = {"rows": 2}
    report = audit_private_artifact(payload)
    located = {(finding.pointer, finding.code) for finding in report.findings}
    assert ("/clipped", "unexpected_value_type") in located
    assert ("/adapter_format", "value_not_allowed") in located
    assert ("/parameters/0/shape", "unknown_nested_payload") in located


def test_missing_fields_and_bounds_are_reported() -> None:
    payload = _status()
    del payload["quorum_status"]
    payload["minimum_group_size"] = 1
    report = audit_private_artifact(payload)
    located = {(finding.pointer, finding.code) for finding in report.findings}
    assert ("/quorum_status", "missing_required_field") in located
    assert ("/minimum_group_size", "value_out_of_bounds") in located


def test_oversized_collections_are_reported_by_schema_and_by_limit() -> None:
    payload = _update()
    payload["parameters"] = [dict(payload["parameters"][0]) for _ in range(1025)]
    assert "oversized_collection" in audit_private_artifact(payload).codes

    status = _status()
    status["aggregate_digest_refs"] = [
        "sha256:" + format(index, "064x") for index in range(9)
    ]
    limits = PrivateArtifactGuardLimits(max_items=8)
    report = audit_private_artifact(status, limits=limits)
    assert ("/aggregate_digest_refs", "oversized_collection") in {
        (finding.pointer, finding.code) for finding in report.findings
    }

    long_value = _metric()
    long_value["metric_id"] = "a" * 80
    report = audit_private_artifact(
        long_value, limits=PrivateArtifactGuardLimits(max_string_length=72)
    )
    assert ("/metric_id", "oversized_value") in {
        (finding.pointer, finding.code) for finding in report.findings
    }


def test_schema_version_drift_is_detected_automatically_and_explicitly() -> None:
    payload = _update()
    payload["schema_version"] = "openmed.training.federated_update_metadata.v2"
    report = audit_private_artifact(payload)
    assert report.artifact_kinds == ("federated_update_metadata",)
    assert report.codes == ("schema_version_drift",)

    report = audit_private_artifact(_lifecycle(), kind="federated_round_status")
    assert "schema_version_drift" in report.codes

    bundle = _evidence()
    bundle["members"][0]["artifact"]["schema_version"] = (
        "openmed.training.federated_round.v9"
    )
    report = audit_private_artifact(bundle)
    assert ("/members/0/artifact/schema_version", "schema_version_drift") in {
        (finding.pointer, finding.code) for finding in report.findings
    }


def test_several_versions_of_one_family_are_detected_exactly() -> None:
    catalog = PrivateArtifactCatalog.default()
    assert audit_private_artifact(_schedule()).artifact_kinds == (
        "federated_round_schedule",
    )
    assert audit_private_artifact(_schedule_v2()).artifact_kinds == (
        "federated_round_schedule_v2",
    )
    v1_with_skew = {**_schedule(), "max_clock_skew_seconds": 60}
    assert "unknown_field" in audit_private_artifact(v1_with_skew).codes

    drifted = _schedule_v2()
    drifted["schema_version"] = "openmed.training.federated_schedule.v3"
    report = audit_private_artifact(drifted, catalog=catalog)
    assert report.artifact_kinds == ("federated_round_schedule_v2",)
    assert report.codes == ("schema_version_drift",)


def _lifecycle_v2_schema(identifier: str) -> dict[str, Any]:
    schema = build_schema("federated_round_lifecycle")
    schema["$id"] = identifier
    schema["properties"]["schema_version"]["const"] = (
        "openmed.training.federated_round.v2"
    )
    return schema


def test_a_later_version_needs_the_same_contract_id() -> None:
    catalog = PrivateArtifactCatalog.default().with_schema(
        "federated_round_lifecycle_v2",
        _lifecycle_v2_schema(
            "urn:openmed:training:federated_round_lifecycle:"
            "openmed.training.federated_round.v2"
        ),
    )
    later = {**_lifecycle(), "schema_version": "openmed.training.federated_round.v2"}
    assert audit_private_artifact(later, catalog=catalog).artifact_kinds == (
        "federated_round_lifecycle_v2",
    )
    assert audit_private_artifact(_lifecycle(), catalog=catalog).passed

    for identifier in (
        "urn:openmed:training:placeholder:openmed.training.federated_round.v2",
        "urn:openmed:training:federated_round_lifecycle:v2",
        None,
    ):
        schema = _lifecycle_v2_schema(identifier or "")
        if identifier is None:
            del schema["$id"]
        with pytest.raises(PrivateArtifactGuardError) as error:
            PrivateArtifactCatalog.default().with_schema("lifecycle_v2", schema)
        assert "placeholder" not in str(error.value)


def test_refinement_branches_are_open_only_under_a_closed_object() -> None:
    floor_policy = build_schema("federated_contribution_floor_policy")
    catalog = PrivateArtifactCatalog.default().with_schema(
        "federated_contribution_floor_policy", floor_policy
    )
    policy = FederatedContributionFloorPolicy().to_dict()
    assert audit_private_artifact(policy, catalog=catalog).passed
    assert (
        "forbidden_site_id"
        in audit_private_artifact(
            {**policy, "site_id": "placeholder-site"}, catalog=catalog
        ).codes
    )
    # Without the guard's opt-in, the record stays uncataloged.
    assert "unknown_artifact_kind" in audit_private_artifact(policy).codes

    open_object = {"type": "object", "properties": {"parent_digest": {}}}
    for lineage in (
        {"anyOf": [open_object, {"type": "null"}]},
        {"oneOf": [open_object]},
        {"allOf": [open_object]},
        {"if": {"type": "object"}, "then": open_object},
    ):
        schema = _sidecar_schema()
        schema["properties"]["lineage"] = lineage
        with pytest.raises(PrivateArtifactGuardError):
            PrivateArtifactCatalog.default().with_schema("checkpoint_sidecar", schema)

    closed = _sidecar_schema()
    closed["properties"]["lineage"]["anyOf"] = [
        {"properties": {"parent_digest": {"pattern": "^sha256:"}}},
        {"required": ["parent_digest"]},
    ]
    assert "checkpoint_sidecar" in (
        PrivateArtifactCatalog.default().with_schema("checkpoint_sidecar", closed).kinds
    )


def test_evidence_members_with_unknown_kinds_fail_closed() -> None:
    bundle = _evidence()
    bundle["members"].append(
        {
            "kind": "placeholder-site-id",
            "digest": _MODEL,
            "artifact": {"examples": ["placeholder example text"]},
        }
    )
    report = audit_private_artifact(bundle)
    located = {(finding.pointer, finding.code) for finding in report.findings}
    assert ("/members/6/kind", "value_not_allowed") in located
    assert ("/members/6/artifact", "unknown_nested_payload") in located
    assert ("/members/6/artifact/examples", "forbidden_example") in located
    _assert_value_free(*_surfaces(report))


# --- Fail closed -------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b'{"schema_version": "x", "state": ', "malformed_json"),
        (
            b'{"schema_version": "openmed.training.federated_round.v1",'
            b' "state": "planned", "state": "planned"}',
            "duplicate_key",
        ),
        (b'{"aggregate_value": NaN}', "non_finite_number"),
        (b'{"aggregate_value": Infinity}', "non_finite_number"),
        (b'{"aggregate_value": 1e999}', "non_finite_number"),
        (b"", "malformed_json"),
        ('{"a": "\u00e9"}'.encode("latin-1"), "artifact_not_utf8"),
        (b'{"schema_version": "openmed.unknown.v1"}', "unknown_artifact_kind"),
        (b"[1, 2, 3]", "unknown_artifact_kind"),
    ],
)
def test_unreadable_json_fails_closed(data: bytes, code: str) -> None:
    report = audit_private_artifact(data, artifact_format="json")
    assert not report.passed
    assert code in report.codes


def test_binary_and_unknown_formats_fail_closed(tmp_path: Path) -> None:
    binary = tmp_path / "adapter.safetensors"
    binary.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}" + bytes(range(256)))
    assert audit_private_artifact(binary).codes == ("binary_artifact_unsupported",)
    assert audit_private_artifact(b"\xff\xfe\x00").codes == (
        "binary_artifact_unsupported",
    )
    assert audit_private_artifact(b"plain words").codes == (
        "unsupported_artifact_format",
    )


def test_unreadable_and_oversized_files_fail_closed(tmp_path: Path) -> None:
    missing = audit_private_artifact(tmp_path / "missing.json")
    assert missing.codes == ("artifact_unreadable",)
    assert missing.artifact_digest is None
    assert audit_private_artifact(tmp_path).codes == ("artifact_unreadable",)

    big = tmp_path / "big.json"
    big.write_text(json.dumps(_metric()), encoding="utf-8")
    report = audit_private_artifact(
        big, limits=PrivateArtifactGuardLimits(max_bytes=16)
    )
    assert report.codes == ("artifact_oversized",)
    assert report.artifact_digest is None
    oversized_bytes = audit_private_artifact(
        json.dumps(_metric()).encode(), limits=PrivateArtifactGuardLimits(max_bytes=16)
    )
    assert oversized_bytes.codes == ("artifact_oversized",)


def test_jsonl_failures_name_the_record(tmp_path: Path) -> None:
    dirty = _lifecycle()
    dirty["client_id"] = "placeholder-client-id"
    lines = [json.dumps(_lifecycle()), "", "{not json", json.dumps(dirty)]
    path = tmp_path / "records.ndjson"
    path.write_text("\n".join(lines), encoding="utf-8")
    report = audit_private_artifact(path)
    assert {(finding.record, finding.code) for finding in report.findings} == {
        (2, "malformed_json"),
        (3, "forbidden_client_id"),
    }
    _assert_value_free(*_surfaces(report))

    assert audit_private_artifact(b"\n\n", artifact_format="jsonl").codes == (
        "empty_artifact",
    )
    many = "\n".join(json.dumps(_lifecycle()) for _ in range(3)).encode()
    limited = audit_private_artifact(
        many, artifact_format="jsonl", limits=PrivateArtifactGuardLimits(max_records=2)
    )
    assert limited.codes == ("too_many_records",)


def test_deeply_nested_inputs_fail_closed_without_echoing_values() -> None:
    nested: Any = {"marker": "placeholder free-form message"}
    for _ in range(40):
        nested = {"opaque": nested}
    payload = _lifecycle()
    payload["opaque"] = nested
    report = audit_private_artifact(payload)
    assert report.codes == ("artifact_too_deep",)
    _assert_value_free(*_surfaces(report))

    bomb = (
        b'{"schema_version":"openmed.training.federated_round.v1","x":'
        + b'["placeholder free-form message",' * 100_000
        + b"0"
        + b"]" * 100_000
        + b"}"
    )
    report = audit_private_artifact(bomb)
    assert report.codes == ("artifact_too_deep",)
    _assert_value_free(*_surfaces(report))

    deep_mapping: Any = "placeholder example text"
    for _ in range(5000):
        deep_mapping = [deep_mapping]
    report = audit_private_artifact({"x": deep_mapping})
    assert report.codes == ("artifact_too_deep",)


def test_malformed_inputs_never_echo_sentinels() -> None:
    for case in FORBIDDEN_FIELD_CASES:
        broken = json.dumps({case.field: case.value})[:-1].encode()
        report = audit_private_artifact(broken, artifact_format="json")
        assert report.codes == ("malformed_json",)
        _assert_value_free(*_surfaces(report))


def test_non_json_mappings_fail_closed() -> None:
    assert audit_private_artifact({"value": float("nan")}).codes == ("non_json_value",)
    assert audit_private_artifact({"value": object()}).codes == ("non_json_value",)
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    assert audit_private_artifact(cyclic).codes == ("non_json_value",)


def test_findings_are_truncated_but_still_fail() -> None:
    payload = _lifecycle()
    for index in range(20):
        payload[f"opaque_{index}"] = index
    report = audit_private_artifact(
        payload, limits=PrivateArtifactGuardLimits(max_findings=5)
    )
    assert len(report.findings) == 5
    assert report.truncated
    assert not report.passed


# --- Text artifacts -----------------------------------------------------------


def test_text_artifacts_report_offsets_only(tmp_path: Path) -> None:
    clean = tmp_path / "summary.txt"
    clean.write_text("round held: quorum_not_met\n", encoding="utf-8")
    assert audit_private_artifact(clean).passed

    leaked = (
        "endpoint https://placeholder.invalid/endpoint\n"
        "stored at /placeholder/path/update.bin\n"
        f"token {_SYNTHETIC_TOKEN}\n"
        "client_id = placeholder-client-id\n"
    )
    path = tmp_path / "summary.md"
    # Write bytes so Windows newline translation cannot shift the offsets.
    path.write_bytes(leaked.encode("utf-8"))
    report = audit_private_artifact(path)
    assert report.artifact_format == "text"
    spans = {
        finding.code: leaked[finding.offset[0] : finding.offset[1]]
        for finding in report.findings
        if finding.offset is not None
    }
    assert spans["forbidden_endpoint"] == "https://placeholder.invalid/endpoint"
    assert spans["forbidden_path"] == "/placeholder/path/update.bin"
    assert spans["forbidden_credential"] == _SYNTHETIC_TOKEN
    assert spans["forbidden_client_id"] == "client_id"
    _assert_value_free(*_surfaces(report))
    assert "/placeholder/path" not in report.to_json()


# --- Catalog extension and API contracts --------------------------------------


def _sidecar_schema(**overrides: Any) -> dict[str, Any]:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "urn:openmed:training:checkpoint_sidecar:test.checkpoint_sidecar.v1",
        "type": "object",
        "additionalProperties": False,
        "required": ["checkpoint_digest", "schema_version"],
        "properties": {
            "schema_version": {"type": "string", "const": "test.checkpoint_sidecar.v1"},
            "checkpoint_digest": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
            "lineage": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"parent_digest": {"type": "string"}},
            },
        },
    }
    schema.update(overrides)
    return schema


def test_catalog_accepts_additional_closed_schemas() -> None:
    catalog = PrivateArtifactCatalog.default().with_schema(
        "checkpoint_sidecar", _sidecar_schema()
    )
    assert "checkpoint_sidecar" in catalog.kinds
    assert catalog.digest != PrivateArtifactCatalog.default().digest
    sidecar = {
        "schema_version": "test.checkpoint_sidecar.v1",
        "checkpoint_digest": _MODEL,
        "lineage": {"parent_digest": _UPDATE, "local_path": "/placeholder/path"},
    }
    report = audit_private_artifact(sidecar, catalog=catalog)
    assert ("/lineage/local_path", "forbidden_path") in {
        (finding.pointer, finding.code) for finding in report.findings
    }
    assert "unknown_artifact_kind" in audit_private_artifact(sidecar).codes


@pytest.mark.parametrize(
    "schema",
    [
        _sidecar_schema(additionalProperties=True),
        _sidecar_schema(
            properties={
                "schema_version": {"const": "test.checkpoint_sidecar.v1"},
                "lineage": {"type": "object"},
            }
        ),
        _sidecar_schema(
            properties={
                "schema_version": {"const": "test.checkpoint_sidecar.v1"},
                "lineage": {"$ref": "https://placeholder.invalid/schema.json"},
            }
        ),
        _sidecar_schema(patternProperties={"^x": {}}),
        _sidecar_schema(required=["checkpoint_digest"]),
        _sidecar_schema(properties={"schema_version": {"const": "unversioned"}}),
        _sidecar_schema(
            properties={
                "schema_version": {"const": "openmed.training.federated_round.v2"}
            }
        ),
        {"type": "object"},
    ],
)
def test_catalog_rejects_open_or_ambiguous_schemas(schema: dict[str, Any]) -> None:
    with pytest.raises(PrivateArtifactGuardError) as error:
        PrivateArtifactCatalog.default().with_schema("checkpoint_sidecar", schema)
    assert "placeholder" not in str(error.value)


def test_catalog_rejects_bad_kinds() -> None:
    catalog = PrivateArtifactCatalog.default()
    with pytest.raises(PrivateArtifactGuardError):
        catalog.with_schema("federated_round_lifecycle", _sidecar_schema())
    with pytest.raises(PrivateArtifactGuardError):
        catalog.with_schema("Placeholder Kind", _sidecar_schema())
    with pytest.raises(PrivateArtifactGuardError):
        catalog.schema("placeholder")
    with pytest.raises(PrivateArtifactGuardError):
        PrivateArtifactCatalog({})


def test_invalid_arguments_are_rejected_without_values() -> None:
    with pytest.raises(TypeError):
        audit_private_artifact("placeholder-site-id")  # type: ignore[arg-type]
    with pytest.raises(PrivateArtifactGuardError) as error:
        audit_private_artifact(_lifecycle(), kind="placeholder-site-id")
    assert "placeholder" not in str(error.value)
    with pytest.raises(PrivateArtifactGuardError):
        audit_private_artifact(_lifecycle(), artifact_format="yaml")
    with pytest.raises(PrivateArtifactGuardError):
        PrivateArtifactGuardLimits(max_depth=0)
    with pytest.raises(PrivateArtifactGuardError):
        PrivateArtifactGuardLimits(max_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(PrivateArtifactGuardError):
        PrivateArtifactFinding(code="placeholder")
    with pytest.raises(PrivateArtifactGuardError):
        PrivateArtifactFinding(code="unknown_field", pointer="/placeholder-site-id")
    with pytest.raises(PrivateArtifactGuardError):
        build_private_evidence_bundle([("placeholder", {})])


def test_summary_keeps_order_and_fails_when_empty() -> None:
    dirty = _metric()
    dirty["patient_count"] = 7
    summary = audit_private_artifacts([_lifecycle(), dirty])
    assert not summary.passed
    assert [report.passed for report in summary.reports] == [True, False]
    assert summary.codes == ("forbidden_patient_count",)
    assert "path" not in json.dumps(summary.to_dict()).replace("pointer", "")
    assert not audit_private_artifacts([]).passed
    assert require_clean_private_artifact(_lifecycle()).passed


def test_classifier_normalises_spelling_variants() -> None:
    assert classify_forbidden_key("Client-ID") == "forbidden_client_id"
    assert classify_forbidden_key("hfToken") == "forbidden_credential"
    assert classify_forbidden_key("per_example_loss") == "forbidden_per_record_value"
    assert classify_forbidden_key("local_loss") == "forbidden_local_metric"
    assert classify_forbidden_key("patient_count_total") == "forbidden_patient_count"
    assert classify_forbidden_key("model_digest") is None
    assert classify_forbidden_key("") is None
    assert classify_forbidden_key(7) is None  # type: ignore[arg-type]


def test_guard_error_is_rooted_under_openmed_error() -> None:
    error = PrivateArtifactGuardError("unknown private artifact kind")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.report is None
    assert str(error) == "unknown private artifact kind"
    assert error.code == "private_artifact_guard_error"
    assert error.to_dict()["message"] == "unknown private artifact kind"
    with pytest.raises(OpenMedError):
        audit_private_artifact(_lifecycle(), kind="placeholder")


def test_module_import_loads_no_training_framework_or_validator() -> None:
    code = (
        "import sys\n"
        "import openmed.training.private_artifact_guard\n"
        "heavy = ('torch', 'transformers', 'cryptography', 'flwr', 'jsonschema')\n"
        "print(','.join(name for name in heavy if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""
