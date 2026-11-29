"""Offline contracts for the private-training JSON Schema catalog."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any, NoReturn

import pytest
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry

from openmed.training.federated_contribution_floors import (
    FEDERATED_CONTRIBUTION_FLOOR_POLICY_SCHEMA_VERSION,
    FEDERATED_CONTRIBUTION_SCHEMA_VERSION,
    FederatedContributionBand,
    FederatedContributionFloorPolicy,
    seal_federated_contribution,
)
from openmed.training.federated_metrics import (
    FEDERATED_METRIC_SCHEMA_VERSION,
    FederatedMetricEnvelope,
    FederatedMetricKind,
    FederatedParticipantCountBand,
    FederatedPrivacyMechanism,
    FederatedUncertaintyMethod,
    build_federated_metric_envelope,
)
from openmed.training.federated_round import (
    FEDERATED_ROUND_SCHEMA_VERSION,
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schedule import (
    FEDERATED_SCHEDULE_SCHEMA_VERSION,
    FEDERATED_SCHEDULE_V2_SCHEMA_VERSION,
    MAX_FEDERATED_CLOCK_SKEW_SECONDS,
    FederatedRoundSchedule,
)
from openmed.training.federated_status import (
    FEDERATED_ROUND_STATUS_SCHEMA_VERSION,
    FederatedCompletionBand,
    FederatedQuorumStatus,
    FederatedRoundReasonCode,
    build_federated_round_status,
)
from openmed.training.federated_update_metadata import (
    _MAX_DIMENSION,
    FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdatePolicy,
)
from openmed.training.private_training_schemas import (
    EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_DIALECT,
    PrivateTrainingSchemaError,
    build_private_training_schemas,
    build_schema,
    render_private_training_schemas,
    render_schema,
)

MODEL = "sha256:" + "a" * 64
UPDATE = "sha256:" + "b" * 64
_BASE = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)
_DAY = timedelta(days=1)


def _lifecycle_payload() -> dict[str, Any]:
    return FederatedRoundLifecycle(state=FederatedRoundState.COLLECTING).to_dict()


def _schedule_payload() -> dict[str, Any]:
    return FederatedRoundSchedule(
        enrollment_starts_at=_BASE,
        update_submission_starts_at=_BASE + _DAY,
        aggregation_starts_at=_BASE + 2 * _DAY,
        evaluation_starts_at=_BASE + 3 * _DAY,
        finishes_at=_BASE + 4 * _DAY,
    ).to_dict()


def _schedule_v2_payload() -> dict[str, Any]:
    return FederatedRoundSchedule(
        enrollment_starts_at=_BASE,
        update_submission_starts_at=_BASE + _DAY,
        aggregation_starts_at=_BASE + 2 * _DAY,
        evaluation_starts_at=_BASE + 3 * _DAY,
        finishes_at=_BASE + 4 * _DAY,
        schema_version=FEDERATED_SCHEDULE_V2_SCHEMA_VERSION,
        max_clock_skew_seconds=120,
    ).to_dict()


def _status_payload() -> dict[str, Any]:
    return build_federated_round_status(
        state=FederatedRoundState.COLLECTING,
        participant_count=10,
        completed_participant_count=6,
        required_quorum=5,
        aggregate_digest_refs=(MODEL,),
    ).to_dict()


def _update_payload() -> dict[str, Any]:
    policy = FederatedUpdatePolicy(
        model_digest=MODEL,
        parameters=(
            FederatedParameterMetadata("adapter.lora_A.weight", (2, 3), "float32"),
            FederatedParameterMetadata("adapter.lora_B.weight", (4, 2), "float32"),
        ),
        max_total_elements=14,
    )
    payload = {
        "schema_version": FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
        "model_digest": MODEL,
        "adapter_format": "dense",
        "parameters": [
            {"name": "adapter.lora_A.weight", "shape": [2, 3], "dtype": "float32"},
            {"name": "adapter.lora_B.weight", "shape": [4, 2], "dtype": "float32"},
        ],
        "total_elements": 14,
        "update_digest": UPDATE,
        "clipped": True,
    }
    return FederatedUpdateMetadata.from_dict(payload, policy=policy).to_dict()


def _metric_payload() -> dict[str, Any]:
    return build_federated_metric_envelope(
        metric_id="round.loss",
        metric_kind=FederatedMetricKind.BOUNDED_MEAN,
        aggregate_value=0.5,
        clipping_lower_bound=0.0,
        clipping_upper_bound=1.0,
        privacy_mechanism=FederatedPrivacyMechanism.LAPLACE,
        privacy_mechanism_version="v1",
        participant_count=100,
    ).to_dict()


def _contribution_policy_payload() -> dict[str, Any]:
    return FederatedContributionFloorPolicy().to_dict()


def _contribution_payload() -> dict[str, Any]:
    return seal_federated_contribution(
        FederatedContributionFloorPolicy(),
        update_digest=UPDATE,
        local_examples=300,
        local_steps=10,
        effective_batch_size=40,
    ).to_dict()


# The released v3.1 catalog, rendered by default.
_STABLE_SCHEMAS = frozenset(
    {
        "federated_round_lifecycle",
        "federated_round_schedule",
        "federated_round_status",
        "federated_update_metadata",
        "federated_aggregate_metric",
    }
)
# Wire records exchanged between sites and a coordinator, cataloged as
# experimental; tests/unit/training/test_private_training_wire_schemas.py
# validates each against its module's strict parser.
_WIRE_RECORD_SCHEMAS = frozenset(
    {
        "federated_client_capabilities",
        "federated_protocol_profile",
        "federated_secure_aggregation_parameters",
        "federated_masking_key_advertisement",
        "federated_masking_roster",
        "federated_masked_update",
        "federated_unmask_request",
        "federated_self_mask_reveal",
        "federated_share_key_advertisement",
        "federated_recovery_roster",
        "federated_encrypted_share",
        "federated_recovery_share_reveal",
        "federated_aggregate_commitment",
        "federated_aggregate_inclusion_receipt",
        "federated_aggregate_exclusion_receipt",
        "federated_fixed_point_codec",
        "federated_identity_request",
        "federated_identity_record",
        "federated_identity_ledger",
        "federated_round_credential",
        "federated_envelope",
        "federated_label_coverage_declaration",
        "federated_holdout_evidence",
    }
)
# Private-learning schemas added in v4.2, cataloged as experimental.
_EXPERIMENTAL_SCHEMAS = (
    frozenset(
        {
            "federated_round_schedule_v2",
            "federated_contribution_floor_policy",
            "federated_contribution_declaration",
            "federated_round_manifest",
        }
    )
    | _WIRE_RECORD_SCHEMAS
)
# Byte digest of the catalog rendering released in v3.1.
_RELEASED_RENDER_SHA256 = (
    "39baf45336aa417a4d17576cf7f61eaa24cccd4051e604bef76a0984815c2be8"
)

_VALID_PAYLOADS: dict[str, Callable[[], dict[str, Any]]] = {
    "federated_round_lifecycle": _lifecycle_payload,
    "federated_round_schedule": _schedule_payload,
    "federated_round_schedule_v2": _schedule_v2_payload,
    "federated_round_status": _status_payload,
    "federated_update_metadata": _update_payload,
    "federated_aggregate_metric": _metric_payload,
    "federated_contribution_floor_policy": _contribution_policy_payload,
    "federated_contribution_declaration": _contribution_payload,
}


def _validator(name: str) -> Draft202012Validator:
    def reject_remote_resolution(uri: str) -> NoReturn:
        raise AssertionError(f"unexpected remote schema resolution: {uri}")

    return Draft202012Validator(
        build_schema(name),
        registry=Registry(retrieve=reject_remote_resolution),
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )


def test_catalog_schemas_are_valid_draft_2020_12_and_accept_payloads(subtests) -> None:
    # The round manifest has its own payload tests below.
    assert set(_VALID_PAYLOADS) == (
        _STABLE_SCHEMAS | _EXPERIMENTAL_SCHEMAS
    ) - _WIRE_RECORD_SCHEMAS - {"federated_round_manifest"}
    for name in sorted(_VALID_PAYLOADS):
        with subtests.test(name=name):
            schema = build_schema(name)

            Draft202012Validator.check_schema(schema)
            assert schema["$schema"] == PRIVATE_TRAINING_SCHEMA_DIALECT
            _validator(name).validate(_VALID_PAYLOADS[name]())


def test_malformed_or_content_bearing_payloads_fail(subtests) -> None:
    for name, mutate in [
        ("federated_round_lifecycle", lambda p: p.update({"extra": 1})),
        ("federated_round_lifecycle", lambda p: p.update({"state": "finished"})),
        (
            "federated_round_lifecycle",
            lambda p: p.update(
                {"schema_version": "openmed.training.federated_round.v2"}
            ),
        ),
        ("federated_round_schedule", lambda p: p.update({"client_ids": ["c1"]})),
        (
            "federated_round_schedule",
            lambda p: p["boundaries"].update({"finishes_at": "2026-09-01T08:00:00"}),
        ),
        (
            "federated_round_schedule",
            lambda p: p["maximum_duration_seconds"].update({"enrollment": 0}),
        ),
        (
            "federated_round_schedule",
            lambda p: p.update({"max_clock_skew_seconds": 60}),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.pop("max_clock_skew_seconds"),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.update({"max_clock_skew_seconds": -1}),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.update({"max_clock_skew_seconds": 901}),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.update({"max_clock_skew_seconds": True}),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.update({"max_clock_skew_seconds": 1.5}),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.update({"schema_version": FEDERATED_SCHEDULE_SCHEMA_VERSION}),
        ),
        (
            "federated_round_schedule_v2",
            lambda p: p.update({"site_clock_offset_seconds": 3}),
        ),
        ("federated_round_status", lambda p: p.update({"site_ids": ["site-a"]})),
        (
            "federated_round_status",
            lambda p: p.update({"participant_count": 1}),
        ),
        ("federated_round_status", lambda p: p.update({"quorum_status": "unknown"})),
        (
            "federated_update_metadata",
            lambda p: p.update({"tensor_shape": [2, 3]}),
        ),
        (
            "federated_update_metadata",
            lambda p: p.update({"adapter_format": "sparse"}),
        ),
        (
            "federated_update_metadata",
            lambda p: p["parameters"][0].update({"dtype": "float128"}),
        ),
        (
            "federated_update_metadata",
            lambda p: p.update({"model_digest": "sha256:synthetic-patient-content"}),
        ),
        ("federated_aggregate_metric", lambda p: p.update({"gradients": [1.0]})),
        (
            "federated_aggregate_metric",
            lambda p: p.update({"metric_kind": "arbitrary"}),
        ),
        (
            "federated_aggregate_metric",
            lambda p: p.update({"privacy_mechanism_version": "latest"}),
        ),
        (
            "federated_contribution_floor_policy",
            lambda p: p.update({"min_local_steps": 1}),
        ),
        (
            "federated_contribution_floor_policy",
            lambda p: p.update({"min_local_examples": 300}),
        ),
        (
            "federated_contribution_floor_policy",
            lambda p: p.update({"min_effective_batch_size": 1 << 17}),
        ),
        (
            "federated_contribution_floor_policy",
            lambda p: p.update({"allow_floors_below_default": True}),
        ),
        (
            "federated_contribution_floor_policy",
            lambda p: p.update({"privacy_mechanism": "none"}),
        ),
        (
            "federated_contribution_declaration",
            lambda p: p.update({"local_examples": 300}),
        ),
        (
            "federated_contribution_declaration",
            lambda p: p.update({"local_step_band": "10"}),
        ),
        (
            "federated_contribution_declaration",
            lambda p: p.update({"contract_digest": "sha256:" + "A" * 64}),
        ),
    ]:
        with subtests.test(name=name, mutate=mutate):
            payload = _VALID_PAYLOADS[name]()
            mutate(payload)

            with pytest.raises(ValidationError):
                _validator(name).validate(payload)


def test_catalog_exposes_every_schema_name_exactly_once() -> None:
    catalog = build_private_training_schemas()
    everything = build_private_training_schemas(include_experimental=True)

    assert set(catalog) == set(PRIVATE_TRAINING_SCHEMA_BUILDERS) == _STABLE_SCHEMAS
    assert set(EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS) == _EXPERIMENTAL_SCHEMAS
    assert set(everything) == _STABLE_SCHEMAS | _EXPERIMENTAL_SCHEMAS
    for name in everything:
        assert everything[name]["$schema"] == PRIVATE_TRAINING_SCHEMA_DIALECT
    # The message lists every name ``build_schema`` accepts, stable and
    # experimental; the names are static catalog keys, never caller input.
    expected_names = ", ".join(sorted(_STABLE_SCHEMAS | _EXPERIMENTAL_SCHEMAS))
    expected_message = (
        f"unknown private-training schema; expected one of: {expected_names}"
    )

    sentinel = "sentinel_unknown_catalog_key_12345"
    with pytest.raises(PrivateTrainingSchemaError) as exc_info:
        build_schema(sentinel)
    assert str(exc_info.value) == expected_message
    assert sentinel not in str(exc_info.value)

    with pytest.raises(PrivateTrainingSchemaError) as exc_info_int:
        build_schema(3)
    assert str(exc_info_int.value) == expected_message

    with pytest.raises(PrivateTrainingSchemaError) as exc_info_render:
        render_schema(sentinel)
    assert str(exc_info_render.value) == expected_message

    with pytest.raises(PrivateTrainingSchemaError) as exc_info_render_int:
        render_schema(3)
    assert str(exc_info_render_int.value) == expected_message


def test_schemas_are_bounded_and_closed() -> None:
    for name in sorted(_VALID_PAYLOADS):
        schema = build_schema(name)
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])

    schedule = build_schema("federated_round_schedule")
    assert (
        schedule["properties"]["maximum_duration_seconds"]["properties"]["enrollment"][
            "anyOf"
        ][0]["maximum"]
        == 365 * 24 * 60 * 60
    )
    schedule_v2 = build_schema("federated_round_schedule_v2")
    skew = schedule_v2["properties"]["max_clock_skew_seconds"]
    assert skew == {
        "type": "integer",
        "minimum": 0,
        "maximum": MAX_FEDERATED_CLOCK_SKEW_SECONDS,
    }
    assert (
        schedule_v2["properties"]["boundaries"] == schedule["properties"]["boundaries"]
    )
    assert (
        schedule_v2["properties"]["maximum_duration_seconds"]
        == schedule["properties"]["maximum_duration_seconds"]
    )
    update = build_schema("federated_update_metadata")
    assert update["properties"]["total_elements"]["minimum"] == 1
    metric = build_schema("federated_aggregate_metric")
    assert metric["properties"]["minimum_group_size"]["minimum"] == 2


def test_schema_fields_enums_and_versions_track_python_sources() -> None:
    lifecycle = build_schema("federated_round_lifecycle")
    schedule = build_schema("federated_round_schedule")
    status = build_schema("federated_round_status")
    update = build_schema("federated_update_metadata")
    metric = build_schema("federated_aggregate_metric")

    assert lifecycle["properties"]["schema_version"]["const"] == (
        FEDERATED_ROUND_SCHEMA_VERSION
    )
    assert lifecycle["properties"]["state"]["enum"] == [
        item.value for item in FederatedRoundState
    ]
    assert schedule["properties"]["schema_version"]["const"] == (
        FEDERATED_SCHEDULE_SCHEMA_VERSION
    )
    schedule_v2 = build_schema("federated_round_schedule_v2")
    assert schedule_v2["properties"]["schema_version"]["const"] == (
        FEDERATED_SCHEDULE_V2_SCHEMA_VERSION
    )
    assert status["properties"]["schema_version"]["const"] == (
        FEDERATED_ROUND_STATUS_SCHEMA_VERSION
    )
    assert status["properties"]["quorum_status"]["enum"] == [
        item.value for item in FederatedQuorumStatus
    ]
    assert status["properties"]["completion_band"]["enum"] == [
        item.value for item in FederatedCompletionBand
    ]
    assert status["properties"]["reason_code"]["anyOf"][0]["enum"] == [
        item.value for item in FederatedRoundReasonCode
    ]
    assert update["properties"]["schema_version"]["const"] == (
        FEDERATED_UPDATE_METADATA_SCHEMA_VERSION
    )
    assert update["properties"]["parameters"]["items"]["properties"]["dtype"][
        "enum"
    ] == ["bfloat16", "float16", "float32", "float64"]
    assert metric["properties"]["schema_version"]["const"] == (
        FEDERATED_METRIC_SCHEMA_VERSION
    )
    assert metric["properties"]["metric_kind"]["enum"] == [
        item.value for item in FederatedMetricKind
    ]
    assert metric["properties"]["privacy_mechanism"]["enum"] == [
        item.value for item in FederatedPrivacyMechanism
    ]
    assert metric["properties"]["participant_count_band"]["enum"] == [
        item.value for item in FederatedParticipantCountBand
    ]
    assert metric["properties"]["uncertainty_method"]["enum"] == [
        item.value for item in FederatedUncertaintyMethod
    ]
    floors = build_schema("federated_contribution_floor_policy")
    contribution = build_schema("federated_contribution_declaration")
    assert floors["properties"]["schema_version"]["const"] == (
        FEDERATED_CONTRIBUTION_FLOOR_POLICY_SCHEMA_VERSION
    )
    assert floors["properties"]["privacy_mechanism"]["enum"] == [
        item.value for item in FederatedPrivacyMechanism
    ]
    assert floors["properties"]["min_local_steps"]["enum"] == [
        item.lower_bound for item in FederatedContributionBand
    ]
    assert contribution["properties"]["schema_version"]["const"] == (
        FEDERATED_CONTRIBUTION_SCHEMA_VERSION
    )
    for field in (
        "local_example_band",
        "local_step_band",
        "effective_batch_size_band",
    ):
        assert contribution["properties"][field]["enum"] == [
            item.value for item in FederatedContributionBand
        ]


def test_schema_rendering_is_byte_stable_and_returns_fresh_mappings() -> None:
    first = build_private_training_schemas()
    first["federated_round_lifecycle"]["properties"].clear()

    encoded = render_private_training_schemas()

    assert build_private_training_schemas()["federated_round_lifecycle"]["properties"]
    assert encoded == render_private_training_schemas()
    assert hashlib.sha256(encoded.encode("ascii")).hexdigest() == (
        _RELEASED_RENDER_SHA256
    )


def test_v1_schedule_schema_render_is_unchanged_by_the_v2_schema() -> None:
    encoded = render_schema("federated_round_schedule")

    assert "max_clock_skew_seconds" not in encoded
    assert hashlib.sha256(encoded.encode("ascii")).hexdigest() == (
        "a0524be7ca290cb802d62b7e474cb6f62ad41f0274d2cda12d8b8d13bee9370e"
    )


def test_metric_schema_rejects_invalid_runtime_contract_combinations(subtests):
    for changes in [
        {"participant_count_band": "suppressed"},
        {"participant_count_band": "suppressed", "aggregate_value": None},
        {"uncertainty_method": "suppressed"},
        {"aggregate_value": None},
        {"confidence_level": 0.5},
        {"uncertainty_lower_bound": 0.1},
        {"uncertainty_upper_bound": 0.9},
        {"uncertainty_method": "confidence_interval"},
        {"metric_kind": "count", "aggregate_value": 0.5},
        {"metric_kind": "count", "clipping_lower_bound": -1},
        {"metric_kind": "count", "clipping_upper_bound": 1.5},
        {"metric_kind": "rate", "clipping_lower_bound": -0.1},
        {"metric_kind": "rate", "clipping_upper_bound": 1.1},
        {"metric_id": "round.loss\n"},
        {"privacy_mechanism_version": "v1\n"},
    ]:
        with subtests.test(changes=changes):
            payload = {**_metric_payload(), **changes}

            with pytest.raises(ValueError):
                FederatedMetricEnvelope.from_dict(payload)
            with pytest.raises(ValidationError):
                _validator("federated_aggregate_metric").validate(payload)


def test_interval_confidence_excludes_both_endpoints(subtests):
    for confidence in [0, 1, -0.1, 1.1]:
        with subtests.test(confidence=confidence):
            payload = {
                **_metric_payload(),
                "uncertainty_method": "confidence_interval",
                "uncertainty_lower_bound": 0.25,
                "uncertainty_upper_bound": 0.75,
                "confidence_level": confidence,
            }

            with pytest.raises(ValidationError):
                _validator("federated_aggregate_metric").validate(payload)


def test_schema_accepts_runtime_releases_and_suppressed_metrics(subtests):
    for kind in list(FederatedMetricKind):
        for participants in [0, 100]:
            for interval in [False, True]:
                with subtests.test(
                    kind=kind, participants=participants, interval=interval
                ):
                    envelope = build_federated_metric_envelope(
                        metric_id="round.metric",
                        metric_kind=kind,
                        aggregate_value=1 if kind is FederatedMetricKind.COUNT else 0.5,
                        clipping_lower_bound=0,
                        clipping_upper_bound=2
                        if kind is FederatedMetricKind.COUNT
                        else 1,
                        privacy_mechanism=FederatedPrivacyMechanism.LAPLACE,
                        privacy_mechanism_version="v1",
                        participant_count=participants,
                        uncertainty_method=(
                            FederatedUncertaintyMethod.CONFIDENCE_INTERVAL
                            if interval
                            else FederatedUncertaintyMethod.NONE
                        ),
                        uncertainty_lower_bound=0 if interval else None,
                        uncertainty_upper_bound=1 if interval else None,
                        confidence_level=0.95 if interval else None,
                    )
                    _validator("federated_aggregate_metric").validate(
                        envelope.to_dict()
                    )


def test_status_schema_rejects_invalid_reason_and_suppression_combinations(subtests):
    for changes in [
        {"reason_code": "operator_cancelled"},
        {"state": "held", "reason_code": None},
        {"state": "aborted", "reason_code": None},
        {"state": "held", "reason_code": "operator_cancelled"},
        {"participant_count": None, "completed_participant_count": 6},
    ]:
        with subtests.test(changes=changes):
            with pytest.raises(ValidationError):
                _validator("federated_round_status").validate(
                    {**_status_payload(), **changes}
                )


def test_status_schema_accepts_runtime_reason_codes_and_suppression(subtests):
    for state, reason in [
        (FederatedRoundState.HELD, FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED),
        (FederatedRoundState.ABORTED, FederatedRoundReasonCode.OPERATOR_CANCELLED),
        (FederatedRoundState.COLLECTING, None),
    ]:
        with subtests.test(state=state, reason=reason):
            payload = build_federated_round_status(
                state=state,
                participant_count=1,
                completed_participant_count=0,
                required_quorum=5,
                reason_code=reason,
            ).to_dict()
            _validator("federated_round_status").validate(payload)


def test_schema_rejects_out_of_range_dimensions_and_newline_digest():
    payload = _update_payload()
    payload["parameters"][0]["shape"] = [_MAX_DIMENSION + 1]
    with pytest.raises(ValidationError):
        _validator("federated_update_metadata").validate(payload)
    payload = _update_payload()
    payload["model_digest"] += "\n"
    with pytest.raises(ValidationError):
        _validator("federated_update_metadata").validate(payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"min_local_examples": 64, "allow_floors_below_default": True},
        {"min_local_steps": 1, "allow_floors_below_default": True},
        {"min_effective_batch_size": 8, "allow_floors_below_default": True},
        {"privacy_mechanism": "gaussian", "min_local_examples": 64},
        {"privacy_mechanism": "laplace", "min_local_steps": 1},
        {
            "privacy_mechanism": "gaussian",
            "min_effective_batch_size": 4,
            "allow_floors_below_default": True,
        },
    ],
)
def test_floor_policy_schema_accepts_runtime_overrides(changes):
    payload = {**_contribution_policy_payload(), **changes}

    FederatedContributionFloorPolicy.from_dict(payload)
    _validator("federated_contribution_floor_policy").validate(payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"min_local_examples": 64},
        {"min_local_steps": 4},
        {"min_effective_batch_size": 16},
        {"privacy_mechanism": "gaussian", "min_local_examples": 32},
        {"privacy_mechanism": "gaussian", "allow_floors_below_default": True},
        {"min_local_steps": 0, "allow_floors_below_default": True},
        {"min_local_steps": 3, "allow_floors_below_default": True},
    ],
)
def test_floor_policy_schema_rejects_unauthorized_lowering(changes):
    payload = {**_contribution_policy_payload(), **changes}

    with pytest.raises(ValueError):
        FederatedContributionFloorPolicy.from_dict(payload)
    with pytest.raises(ValidationError):
        _validator("federated_contribution_floor_policy").validate(payload)


def test_schema_ids_are_unique_and_fragment_definitions_resolve_offline():
    catalog = build_private_training_schemas(include_experimental=True)
    identifiers = [schema["$id"] for schema in catalog.values()]
    assert len(identifiers) == len(set(identifiers))
    for schema in catalog.values():
        assert schema["$id"].startswith("urn:openmed:training:")
        assert schema["properties"]["schema_version"]["const"] in schema["$id"]
    metric = catalog["federated_aggregate_metric"]
    assert metric["$defs"]
    assert metric["properties"]["aggregate_value"]["$ref"] == "#/$defs/nullableNumber"
    _validator("federated_aggregate_metric").validate(_metric_payload())
    assert json.loads(render_private_training_schemas(include_experimental=True)) == (
        catalog
    )
    assert json.loads(render_private_training_schemas()) == {
        name: catalog[name] for name in _STABLE_SCHEMAS
    }


# Experimental round-manifest entry (#5318).

_MANIFEST_SCHEMA = "federated_round_manifest"
_MANIFEST_RENDER_SHA256 = (
    "4732eaa0863386ba8eaf9df6898d26dcd6da9b4e766f2dd49f5ee8dbf37b6497"
)


def _manifest_payloads() -> list[dict[str, Any]]:
    from openmed.training.federated.round_manifest import FederatedRoundPrivacy
    from tests.fixtures.federated_round_manifests import (
        synthetic_round_manifest,
        synthetic_update_policy,
    )

    first = synthetic_round_manifest()
    second = synthetic_round_manifest(
        round_index=1, previous_manifest_digest=first.digest, expected_metrics=()
    )
    plain = synthetic_round_manifest(
        update_policy=synthetic_update_policy(require_clipped=False),
        privacy=FederatedRoundPrivacy(minimum_group_size=10),
    )
    return [manifest.to_dict() for manifest in (first, second, plain)]


def _python_accepts(payload: dict[str, Any]) -> bool:
    import warnings

    from openmed.training.federated.round_manifest import (
        FederatedRoundManifest,
        FederatedRoundManifestError,
    )
    from openmed.utils.stability import OpenMedExperimentalWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        try:
            FederatedRoundManifest.from_json(json.dumps(payload))
        except FederatedRoundManifestError:
            return False
    return True


def _schema_accepts(payload: dict[str, Any]) -> bool:
    return not list(_validator(_MANIFEST_SCHEMA).iter_errors(payload))


def test_round_manifest_schema_is_experimental_and_outside_the_stable_render():
    assert _MANIFEST_SCHEMA not in PRIVATE_TRAINING_SCHEMA_BUILDERS
    assert _MANIFEST_SCHEMA not in build_private_training_schemas()
    catalog = build_private_training_schemas(include_experimental=True)
    assert set(catalog) == {
        *PRIVATE_TRAINING_SCHEMA_BUILDERS,
        *EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    }
    assert _MANIFEST_SCHEMA in EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS
    schema = build_schema(_MANIFEST_SCHEMA)
    assert "Experimental" in schema["$comment"]
    assert json.loads(render_private_training_schemas(include_experimental=True)) == (
        catalog
    )
    identifiers = [item["$id"] for item in catalog.values()]
    assert len(identifiers) == len(set(identifiers))


def test_round_manifest_schema_renders_byte_stably_and_resolves_offline():
    Draft202012Validator.check_schema(build_schema(_MANIFEST_SCHEMA))
    first = build_schema(_MANIFEST_SCHEMA)
    first["properties"].clear()
    encoded = render_schema(_MANIFEST_SCHEMA)

    assert build_schema(_MANIFEST_SCHEMA)["properties"]
    assert encoded == render_schema(_MANIFEST_SCHEMA)
    assert hashlib.sha256(encoded.encode("ascii")).hexdigest() == (
        _MANIFEST_RENDER_SHA256
    )
    assert "$ref" not in encoded
    assert '"$id"' not in json.dumps(build_schema(_MANIFEST_SCHEMA)["properties"])


def test_round_manifest_schema_accepts_manifests_from_the_python_builder():
    for payload in _manifest_payloads():
        _validator(_MANIFEST_SCHEMA).validate(payload)
        assert _python_accepts(payload)


def test_round_manifest_schema_rejects_unknown_fields_versions_and_digests(subtests):
    base = _manifest_payloads()[0]
    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("top-level field", lambda p: p.update({"site_id": "placeholder-site-id"})),
        ("policy field", lambda p: p["update_policy"].update({"path": "/x"})),
        (
            "parameter field",
            lambda p: p["update_policy"]["parameters"][0].update({"values": [1]}),
        ),
        ("optimizer field", lambda p: p["optimizer"].update({"seed": 7})),
        ("privacy field", lambda p: p["privacy"].update({"noise_seed": 7})),
        ("cohort field", lambda p: p["cohort"].update({"sites": ["a"]})),
        ("schedule field", lambda p: p["schedule"].update({"endpoint": "x"})),
        ("missing field", lambda p: p.pop("cohort")),
        (
            "version",
            lambda p: p.update(
                {"schema_version": "openmed.training.federated.round_manifest.v2"}
            ),
        ),
        ("schedule version", lambda p: p["schedule"].update({"schema_version": "v0"})),
        ("digest", lambda p: p.update({"federation_ref": "sha256:" + "A" * 64})),
        (
            "digest newline",
            lambda p: p.update(
                {"protocol_profile_digest": p["protocol_profile_digest"] + "\n"}
            ),
        ),
        (
            "previous digest",
            lambda p: p.update({"previous_manifest_digest": "sha256:00"}),
        ),
        (
            "model digest",
            lambda p: p["update_policy"].update({"model_digest": "md5:00"}),
        ),
        ("optimizer enum", lambda p: p["optimizer"].update({"name": "lbfgs"})),
        (
            "band enum",
            lambda p: p["cohort"].update({"minimum_example_count_band": "1000"}),
        ),
        ("metric id", lambda p: p.update({"expected_metrics": ["Bad Metric"]})),
        ("duplicate metric", lambda p: p.update({"expected_metrics": ["a", "a"]})),
    ]
    for label, mutate in mutations:
        with subtests.test(mutation=label):
            payload = copy.deepcopy(base)
            mutate(payload)
            assert not _schema_accepts(payload)
            assert not _python_accepts(payload)


def test_round_manifest_schema_bounds_match_the_python_validator(subtests):
    base = _manifest_payloads()[0]
    cases = [
        ("round_index", (), [0, -1, 2**31, 1.5]),
        ("learning_rate", ("optimizer",), [1.0, 0.0, 1.000001, 1e-9]),
        ("weight_decay", ("optimizer",), [0.0, 1.0, -0.1, 1.1]),
        ("local_epochs", ("optimizer",), [1, 1000, 0, 1001]),
        ("batch_size", ("optimizer",), [1, 65536, 0, 65537]),
        ("minimum_group_size", ("privacy",), [5, 10, 4, 10001]),
        ("clipping_norm", ("privacy",), [1e6, 0.5, 0, 1e6 + 1]),
        ("noise_multiplier", ("privacy",), [1e3, 0.1, 0, 1001]),
        ("target_epsilon", ("privacy",), [100, 0.01, 0, 100.5]),
        ("target_delta", ("privacy",), [1e-3, 1e-9, 0, 2e-3]),
        ("maximum_participants", ("cohort",), [100000, 10, 100001]),
        ("max_total_elements", ("update_policy",), [128, 2**63 - 1, 0]),
    ]
    for field, path, values in cases:
        for value in values:
            with subtests.test(field=field, value=value):
                payload = copy.deepcopy(base)
                target = payload
                for key in path:
                    target = target[key]
                target[field] = value
                if field == "round_index" and value == 2**31:
                    payload["previous_manifest_digest"] = "sha256:" + "d" * 64
                assert _schema_accepts(payload) == _python_accepts(payload)


def test_round_manifest_schema_tracks_python_sources():
    from openmed.training.federated import capabilities, round_manifest

    schema = build_schema(_MANIFEST_SCHEMA)
    properties = schema["properties"]

    assert properties["schema_version"]["const"] == (
        round_manifest.FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION
    )
    assert round_manifest.FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION in schema["$id"]
    assert set(schema["required"]) == round_manifest._MANIFEST_FIELDS
    for name, fields in (
        ("update_policy", round_manifest._POLICY_FIELDS),
        ("optimizer", round_manifest._OPTIMIZER_FIELDS),
        ("privacy", round_manifest._PRIVACY_FIELDS),
        ("cohort", round_manifest._COHORT_FIELDS),
    ):
        assert set(properties[name]["required"]) == fields
        assert set(properties[name]["properties"]) == fields
        assert properties[name]["additionalProperties"] is False
    assert properties["optimizer"]["properties"]["name"]["enum"] == [
        item.value for item in round_manifest.FederatedOptimizer
    ]
    assert properties["cohort"]["properties"]["minimum_example_count_band"]["enum"] == [
        item.value for item in capabilities.FederatedExampleCountBand
    ]
    assert properties["expected_metrics"]["maxItems"] == (
        round_manifest.MAX_FEDERATED_EXPECTED_METRICS
    )
    assert properties["round_index"]["maximum"] == (
        round_manifest.MAX_FEDERATED_ROUND_INDEX
    )
    assert properties["schedule"]["properties"]["schema_version"]["const"] == (
        FEDERATED_SCHEDULE_SCHEMA_VERSION
    )
    assert (
        properties["update_policy"]["properties"]["parameters"]
        == (build_schema("federated_update_metadata")["properties"]["parameters"])
    )


def test_cross_field_rules_stay_in_the_python_validator():
    payload = _manifest_payloads()[0]
    payload["round_index"] = 1  # round binding requires a previous digest

    assert _schema_accepts(payload)
    assert not _python_accepts(payload)


def test_importing_the_catalog_does_not_import_the_manifest_module():
    import subprocess
    import sys

    script = (
        "import sys\n"
        "import openmed.training.private_training_schemas as catalog\n"
        "catalog.render_private_training_schemas()\n"
        "print('openmed.training.federated.round_manifest' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
