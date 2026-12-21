"""Draft 2020-12 schema export for private-training metadata.

The exported schemas are self-contained and use only fragment-local references.
They describe the public federated training JSON projections without
importing a validator, reading model contents, or contacting a schema registry.
Cross-field arithmetic remains enforced by the Python validators.

The stable catalog released in v3.1 (lifecycle, schedule, round status, update
metadata and aggregate metric envelopes) is
:data:`PRIVATE_TRAINING_SCHEMA_BUILDERS` and is the default render. The
private-learning schemas added in v4.2 (the clock-skew aware v2 schedule,
contribution floor contracts and declarations, round manifests, and the wire
records sites and coordinators exchange: capability envelopes, protocol
profiles, secure-aggregation and dropout-recovery messages, aggregate
commitments and receipts, fixed-point codecs, identity requests, records,
ledgers and round credentials, transport envelopes, label coverage
declarations and holdout evidence) are experimental and live in
:data:`EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS`, opt-in through
``include_experimental=True`` or :func:`build_schema`.

Every cataloged schema, stable or experimental, is also registered, with owner
``private-learning``, its version and its stability, in the public schema
contract registry (:mod:`openmed.core.schemas.contract_registry`) and as a
record family in the stored-record migration registry
(:mod:`openmed.core.record_migrations`). Both registrations read
:data:`PRIVATE_TRAINING_SCHEMA_REGISTRATIONS` and refuse a catalog builder
that has no registration.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Mapping

from openmed.training.federated_metrics import (
    FEDERATED_METRIC_SCHEMA_VERSION,
    FederatedMetricKind,
    FederatedParticipantCountBand,
    FederatedPrivacyMechanism,
    FederatedUncertaintyMethod,
)
from openmed.training.federated_round import (
    FEDERATED_ROUND_SCHEMA_VERSION,
    FederatedRoundState,
)
from openmed.training.federated_schedule import (
    FEDERATED_SCHEDULE_SCHEMA_VERSION,
    FEDERATED_SCHEDULE_V2_SCHEMA_VERSION,
    MAX_FEDERATED_CLOCK_SKEW_SECONDS,
    MAX_FEDERATED_PHASE_DURATION_SECONDS,
)
from openmed.training.federated_status import (
    _ABORT_REASON_CODES,
    _HOLD_REASON_CODES,
    DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE,
    FEDERATED_ROUND_STATUS_SCHEMA_VERSION,
    FederatedCompletionBand,
    FederatedQuorumStatus,
    FederatedRoundReasonCode,
)
from openmed.training.federated_update_metadata import (
    _DTYPES,
    _MAX_DIMENSION,
    _MAX_ELEMENTS,
    _MAX_PARAMETERS,
    _MAX_RANK,
    _PARAMETER_FIELDS,
    _UPDATE_FIELDS,
    FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
)

if TYPE_CHECKING:
    from openmed.core.record_migrations import MigratorRegistry
    from openmed.core.schemas.contract_registry import SchemaContractRegistry

PRIVATE_TRAINING_SCHEMA_DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"

_DIGEST_PATTERN: Final = r"^sha256:[0-9a-f]{64}(?![\s\S])"
_CANONICAL_UTC_TIMESTAMP: Final = (
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?Z(?![\s\S])"
)
_METRIC_ID_PATTERN: Final = r"^[a-z][a-z0-9_.-]{0,63}(?![\s\S])"
_MECHANISM_VERSION_PATTERN: Final = r"^v[1-9][0-9]{0,3}(?![\s\S])"
_PARAMETER_NAME_PATTERN: Final = (
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+))*(?![\s\S])"
)
_BASE64_PATTERN: Final = (
    r"^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?(?![\s\S])"
)
_IDENTITY_LEDGER_FIELDS: Final = frozenset({"schema_version", "authority", "records"})

_SCHEDULE_BOUNDARY_FIELDS: Final = frozenset(
    {
        "aggregation_starts_at",
        "enrollment_starts_at",
        "evaluation_starts_at",
        "finishes_at",
        "update_submission_starts_at",
    }
)
_SCHEDULE_MAXIMUM_FIELDS: Final = frozenset(
    {"aggregation", "enrollment", "evaluation", "update_submission"}
)


def build_federated_round_lifecycle_schema() -> dict[str, Any]:
    """Build the JSON Schema for federated round lifecycle payloads.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping. Mutating the
        returned mapping cannot affect a later export.
    """

    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:federated_round_lifecycle:{FEDERATED_ROUND_SCHEMA_VERSION}",
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "state"],
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_ROUND_SCHEMA_VERSION,
            },
            "state": {
                "type": "string",
                "enum": [item.value for item in FederatedRoundState],
            },
        },
    }


def build_federated_round_schedule_schema() -> dict[str, Any]:
    """Build the JSON Schema for federated round schedule payloads."""

    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:federated_round_schedule:{FEDERATED_SCHEDULE_SCHEMA_VERSION}",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "boundaries",
            "maximum_duration_seconds",
            "schema_version",
        ],
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_SCHEDULE_SCHEMA_VERSION,
            },
            "boundaries": {
                "type": "object",
                "additionalProperties": False,
                "required": sorted(_SCHEDULE_BOUNDARY_FIELDS),
                "properties": {
                    field: {
                        "type": "string",
                        "pattern": _CANONICAL_UTC_TIMESTAMP,
                        "format": "date-time",
                    }
                    for field in sorted(_SCHEDULE_BOUNDARY_FIELDS)
                },
            },
            "maximum_duration_seconds": {
                "type": "object",
                "additionalProperties": False,
                "required": sorted(_SCHEDULE_MAXIMUM_FIELDS),
                "properties": {
                    field: {
                        "anyOf": [
                            {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": MAX_FEDERATED_PHASE_DURATION_SECONDS,
                            },
                            {"type": "null"},
                        ]
                    }
                    for field in sorted(_SCHEDULE_MAXIMUM_FIELDS)
                },
            },
        },
    }


def build_federated_round_schedule_v2_schema() -> dict[str, Any]:
    """Build the JSON Schema for skew-aware federated schedule payloads.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping. It extends the v1
        schedule shape with the required ``max_clock_skew_seconds`` bound.
    """

    schema = build_federated_round_schedule_schema()
    schema["$id"] = (
        "urn:openmed:training:federated_round_schedule:"
        f"{FEDERATED_SCHEDULE_V2_SCHEMA_VERSION}"
    )
    schema["required"] = sorted([*schema["required"], "max_clock_skew_seconds"])
    schema["properties"]["schema_version"]["const"] = (
        FEDERATED_SCHEDULE_V2_SCHEMA_VERSION
    )
    schema["properties"]["max_clock_skew_seconds"] = {
        "type": "integer",
        "minimum": 0,
        "maximum": MAX_FEDERATED_CLOCK_SKEW_SECONDS,
    }
    return schema


def build_federated_round_status_schema() -> dict[str, Any]:
    """Build the JSON Schema for federated round status payloads."""

    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:federated_round_status:{FEDERATED_ROUND_STATUS_SCHEMA_VERSION}",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "aggregate_digest_refs",
            "completed_participant_count",
            "completion_band",
            "minimum_group_size",
            "participant_count",
            "quorum_status",
            "reason_code",
            "schema_version",
            "state",
        ],
        "allOf": [
            {
                "if": {
                    "properties": {"state": {"const": FederatedRoundState.HELD.value}}
                },
                "then": {
                    "properties": {
                        "reason_code": {
                            "enum": sorted(item.value for item in _HOLD_REASON_CODES)
                        }
                    }
                },
            },
            {
                "if": {
                    "properties": {
                        "state": {"const": FederatedRoundState.ABORTED.value}
                    }
                },
                "then": {
                    "properties": {
                        "reason_code": {
                            "enum": sorted(item.value for item in _ABORT_REASON_CODES)
                        }
                    }
                },
            },
            {
                "if": {
                    "properties": {
                        "state": {
                            "not": {
                                "enum": [
                                    FederatedRoundState.HELD.value,
                                    FederatedRoundState.ABORTED.value,
                                ]
                            }
                        }
                    }
                },
                "then": {"properties": {"reason_code": {"type": "null"}}},
            },
            {
                "if": {"properties": {"participant_count": {"type": "null"}}},
                "then": {
                    "properties": {"completed_participant_count": {"type": "null"}}
                },
            },
        ],
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_ROUND_STATUS_SCHEMA_VERSION,
            },
            "state": {
                "type": "string",
                "enum": [item.value for item in FederatedRoundState],
            },
            "quorum_status": {
                "type": "string",
                "enum": [item.value for item in FederatedQuorumStatus],
            },
            "participant_count": {
                "anyOf": [
                    {"type": "integer", "minimum": 2},
                    {"type": "null"},
                ]
            },
            "completed_participant_count": {
                "anyOf": [
                    {"type": "integer", "minimum": 2},
                    {"type": "null"},
                ]
            },
            "minimum_group_size": {
                "type": "integer",
                "minimum": 2,
            },
            "completion_band": {
                "type": "string",
                "enum": [item.value for item in FederatedCompletionBand],
            },
            "reason_code": {
                "anyOf": [
                    {
                        "type": "string",
                        "enum": [item.value for item in FederatedRoundReasonCode],
                    },
                    {"type": "null"},
                ]
            },
            "aggregate_digest_refs": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "pattern": _DIGEST_PATTERN},
            },
        },
    }


def build_federated_update_metadata_schema() -> dict[str, Any]:
    """Build the JSON Schema for federated update metadata payloads."""

    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:federated_update_metadata:{FEDERATED_UPDATE_METADATA_SCHEMA_VERSION}",
        "type": "object",
        "additionalProperties": False,
        "required": sorted(_UPDATE_FIELDS),
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
            },
            "model_digest": {
                "type": "string",
                "pattern": _DIGEST_PATTERN,
            },
            "adapter_format": {"const": "dense"},
            "parameters": {
                "type": "array",
                "minItems": 1,
                "maxItems": _MAX_PARAMETERS,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": sorted(_PARAMETER_FIELDS),
                    "properties": {
                        "name": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 256,
                            "pattern": _PARAMETER_NAME_PATTERN,
                        },
                        "shape": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": _MAX_RANK,
                            "items": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": _MAX_DIMENSION,
                            },
                        },
                        "dtype": {
                            "type": "string",
                            "enum": sorted(_DTYPES),
                        },
                    },
                },
            },
            "total_elements": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_ELEMENTS,
            },
            "update_digest": {
                "type": "string",
                "pattern": _DIGEST_PATTERN,
            },
            "clipped": {"type": "boolean"},
        },
    }


def build_federated_aggregate_metric_schema() -> dict[str, Any]:
    """Build the JSON Schema for federated aggregate metric envelopes."""

    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:federated_aggregate_metric:{FEDERATED_METRIC_SCHEMA_VERSION}",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "aggregate_value",
            "clipping_lower_bound",
            "clipping_upper_bound",
            "confidence_level",
            "metric_id",
            "metric_kind",
            "minimum_group_size",
            "participant_count_band",
            "privacy_mechanism",
            "privacy_mechanism_version",
            "schema_version",
            "uncertainty_lower_bound",
            "uncertainty_method",
            "uncertainty_upper_bound",
        ],
        "$defs": {
            "number": {"type": "number"},
            "nullableNumber": {"type": ["number", "null"]},
            "confidence": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
            },
        },
        "allOf": [
            {
                "if": {
                    "properties": {
                        "participant_count_band": {
                            "const": FederatedParticipantCountBand.SUPPRESSED.value
                        }
                    }
                },
                "then": {
                    "properties": {
                        "aggregate_value": {"type": "null"},
                        "uncertainty_method": {
                            "const": FederatedUncertaintyMethod.SUPPRESSED.value
                        },
                    }
                },
                "else": {
                    "properties": {
                        "aggregate_value": {"type": "number"},
                        "uncertainty_method": {
                            "enum": [
                                FederatedUncertaintyMethod.NONE.value,
                                FederatedUncertaintyMethod.CONFIDENCE_INTERVAL.value,
                            ]
                        },
                    }
                },
            },
            {
                "if": {
                    "properties": {
                        "uncertainty_method": {
                            "enum": [
                                FederatedUncertaintyMethod.NONE.value,
                                FederatedUncertaintyMethod.SUPPRESSED.value,
                            ]
                        }
                    }
                },
                "then": {
                    "properties": {
                        field: {"type": "null"}
                        for field in (
                            "uncertainty_lower_bound",
                            "uncertainty_upper_bound",
                            "confidence_level",
                        )
                    }
                },
                "else": {
                    "properties": {
                        field: {"type": "number"}
                        for field in (
                            "uncertainty_lower_bound",
                            "uncertainty_upper_bound",
                            "confidence_level",
                        )
                    }
                },
            },
            {
                "if": {
                    "properties": {
                        "metric_kind": {"const": FederatedMetricKind.COUNT.value}
                    }
                },
                "then": {
                    "properties": {
                        "aggregate_value": {"type": ["integer", "null"], "minimum": 0},
                        "clipping_lower_bound": {"type": "integer", "minimum": 0},
                        "clipping_upper_bound": {"type": "integer", "minimum": 0},
                    }
                },
            },
            {
                "if": {
                    "properties": {
                        "metric_kind": {"const": FederatedMetricKind.RATE.value}
                    }
                },
                "then": {
                    "properties": {
                        field: {"minimum": 0, "maximum": 1}
                        for field in (
                            "aggregate_value",
                            "clipping_lower_bound",
                            "clipping_upper_bound",
                            "uncertainty_lower_bound",
                            "uncertainty_upper_bound",
                        )
                    }
                },
            },
        ],
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_METRIC_SCHEMA_VERSION,
            },
            "metric_id": {
                "type": "string",
                "pattern": _METRIC_ID_PATTERN,
            },
            "metric_kind": {
                "type": "string",
                "enum": [item.value for item in FederatedMetricKind],
            },
            "aggregate_value": {"$ref": "#/$defs/nullableNumber"},
            "clipping_lower_bound": {"$ref": "#/$defs/number"},
            "clipping_upper_bound": {"$ref": "#/$defs/number"},
            "privacy_mechanism": {
                "type": "string",
                "enum": [item.value for item in FederatedPrivacyMechanism],
            },
            "privacy_mechanism_version": {
                "type": "string",
                "pattern": _MECHANISM_VERSION_PATTERN,
            },
            "minimum_group_size": {
                "type": "integer",
                "minimum": 2,
            },
            "participant_count_band": {
                "type": "string",
                "enum": [item.value for item in FederatedParticipantCountBand],
            },
            "uncertainty_method": {
                "type": "string",
                "enum": [item.value for item in FederatedUncertaintyMethod],
            },
            "uncertainty_lower_bound": {"$ref": "#/$defs/nullableNumber"},
            "uncertainty_upper_bound": {"$ref": "#/$defs/nullableNumber"},
            "confidence_level": {"$ref": "#/$defs/confidence"},
        },
    }


def build_federated_contribution_floor_policy_schema() -> dict[str, Any]:
    """Build the JSON Schema for federated contribution floor contracts.

    Returns:
        A new Draft 2020-12 schema mapping. Floors below the defaults for the
        declared privacy mechanism require ``allow_floors_below_default``,
        and that field requires at least one lowered floor.
    """

    # Imported here so that importing this catalog stays import-light.
    from openmed.training.federated_contribution_floors import (
        _DP_MECHANISMS,
        _FLOOR_FIELDS,
        _POLICY_FIELDS,
        DEFAULT_DP_CONTRIBUTION_FLOORS,
        DEFAULT_NON_DP_CONTRIBUTION_FLOORS,
        FEDERATED_CONTRIBUTION_FLOOR_POLICY_SCHEMA_VERSION,
        FederatedContributionBand,
    )

    dp = sorted(item.value for item in _DP_MECHANISMS)
    non_dp = sorted(
        item.value for item in FederatedPrivacyMechanism if item not in _DP_MECHANISMS
    )
    conditions = []
    for mechanisms, defaults in (
        (non_dp, DEFAULT_NON_DP_CONTRIBUTION_FLOORS),
        (dp, DEFAULT_DP_CONTRIBUTION_FLOORS),
    ):
        for override in (False, True):
            condition = {
                "properties": {
                    "privacy_mechanism": {"enum": mechanisms},
                    "allow_floors_below_default": {"const": override},
                }
            }
            if override:
                consequence = {
                    "anyOf": [
                        {"properties": {field: {"maximum": defaults[field] - 1}}}
                        for field in _FLOOR_FIELDS
                        if defaults[field] > 1
                    ]
                }
            else:
                consequence = {
                    "properties": {
                        field: {"minimum": defaults[field]} for field in _FLOOR_FIELDS
                    }
                }
            conditions.append({"if": condition, "then": consequence})
    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": (
            "urn:openmed:training:federated_contribution_floor_policy:"
            f"{FEDERATED_CONTRIBUTION_FLOOR_POLICY_SCHEMA_VERSION}"
        ),
        "type": "object",
        "additionalProperties": False,
        "required": sorted(_POLICY_FIELDS),
        "allOf": conditions,
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_CONTRIBUTION_FLOOR_POLICY_SCHEMA_VERSION,
            },
            "privacy_mechanism": {
                "type": "string",
                "enum": [item.value for item in FederatedPrivacyMechanism],
            },
            **{
                field: {
                    "type": "integer",
                    "enum": [band.lower_bound for band in FederatedContributionBand],
                }
                for field in _FLOOR_FIELDS
            },
            "allow_floors_below_default": {"type": "boolean"},
        },
    }


def build_federated_contribution_declaration_schema() -> dict[str, Any]:
    """Build the JSON Schema for band-only federated contribution declarations."""

    # Imported here so that importing this catalog stays import-light.
    from openmed.training.federated_contribution_floors import (
        _BAND_FIELDS,
        _DECLARATION_FIELDS,
        FEDERATED_CONTRIBUTION_SCHEMA_VERSION,
        FederatedContributionBand,
    )

    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": (
            "urn:openmed:training:federated_contribution_declaration:"
            f"{FEDERATED_CONTRIBUTION_SCHEMA_VERSION}"
        ),
        "type": "object",
        "additionalProperties": False,
        "required": sorted(_DECLARATION_FIELDS),
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_CONTRIBUTION_SCHEMA_VERSION,
            },
            "contract_digest": {"type": "string", "pattern": _DIGEST_PATTERN},
            "update_digest": {"type": "string", "pattern": _DIGEST_PATTERN},
            **{
                field: {
                    "type": "string",
                    "enum": [band.value for band in FederatedContributionBand],
                }
                for field in _BAND_FIELDS
            },
        },
    }


def build_federated_round_manifest_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for federated round manifests.

    The schema binds field sets, enums, bounds and the version constant to
    :mod:`openmed.training.federated.round_manifest`. Cross-field rules, such
    as round binding, clipping agreement, quorum size and digest drift, stay
    in the Python validator. The manifest module is imported only when this
    builder runs, so importing this catalog stays light.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import capabilities, round_manifest

    schedule = build_federated_round_schedule_schema()
    del schedule["$schema"], schedule["$id"]
    parameter = build_federated_update_metadata_schema()["properties"]["parameters"]

    def digest() -> dict[str, Any]:
        return {"type": "string", "pattern": _DIGEST_PATTERN}

    def bounded(maximum: float) -> dict[str, Any]:
        return {"type": "number", "exclusiveMinimum": 0, "maximum": maximum}

    def nullable(schema: dict[str, Any]) -> dict[str, Any]:
        return {"anyOf": [schema, {"type": "null"}]}

    def closed(fields: frozenset[str], properties: dict[str, Any]) -> dict[str, Any]:
        if set(properties) != fields:
            raise PrivateTrainingSchemaError("round manifest schema fields drifted")
        return {
            "type": "object",
            "additionalProperties": False,
            "required": sorted(fields),
            "properties": properties,
        }

    version = round_manifest.FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION

    def participants() -> dict[str, Any]:
        return {
            "type": "integer",
            "minimum": 2,
            "maximum": round_manifest.MAX_FEDERATED_PARTICIPANTS,
        }

    schema = closed(
        round_manifest._MANIFEST_FIELDS,
        {
            "schema_version": {"type": "string", "const": version},
            "federation_ref": digest(),
            "round_index": {
                "type": "integer",
                "minimum": 0,
                "maximum": round_manifest.MAX_FEDERATED_ROUND_INDEX,
            },
            "previous_manifest_digest": nullable(digest()),
            "protocol_profile_digest": digest(),
            "capability_requirements_digest": digest(),
            "update_policy": closed(
                round_manifest._POLICY_FIELDS,
                {
                    "model_digest": digest(),
                    "adapter_format": {"const": "dense"},
                    "parameters": parameter,
                    "require_clipped": {"type": "boolean"},
                    "max_total_elements": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_ELEMENTS,
                    },
                },
            ),
            "optimizer": closed(
                round_manifest._OPTIMIZER_FIELDS,
                {
                    "name": {
                        "type": "string",
                        "enum": [
                            item.value for item in round_manifest.FederatedOptimizer
                        ],
                    },
                    "learning_rate": bounded(1.0),
                    "weight_decay": {"type": "number", "minimum": 0, "maximum": 1.0},
                    "local_epochs": {"type": "integer", "minimum": 1, "maximum": 1_000},
                    "batch_size": {"type": "integer", "minimum": 1, "maximum": 65_536},
                },
            ),
            "privacy": closed(
                round_manifest._PRIVACY_FIELDS,
                {
                    "minimum_group_size": {
                        "type": "integer",
                        "minimum": DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE,
                        "maximum": capabilities.MAX_FEDERATED_MINIMUM_GROUP_SIZE,
                    },
                    "clipping_norm": nullable(bounded(1e6)),
                    "noise_multiplier": nullable(bounded(1e3)),
                    "target_epsilon": nullable(
                        bounded(capabilities.MAX_FEDERATED_EPSILON)
                    ),
                    "target_delta": nullable(bounded(capabilities.MAX_FEDERATED_DELTA)),
                },
            ),
            "cohort": closed(
                round_manifest._COHORT_FIELDS,
                {
                    "minimum_participants": participants(),
                    "maximum_participants": participants(),
                    "minimum_example_count_band": {
                        "type": "string",
                        "enum": [
                            item.value
                            for item in capabilities.FederatedExampleCountBand
                        ],
                    },
                },
            ),
            "schedule": schedule,
            "expected_metrics": {
                "type": "array",
                "maxItems": round_manifest.MAX_FEDERATED_EXPECTED_METRICS,
                "uniqueItems": True,
                "items": {"type": "string", "pattern": _METRIC_ID_PATTERN},
            },
        },
    )
    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:federated_round_manifest:{version}",
        "$comment": (
            "Experimental private-learning schema; it may change in a minor "
            "release until general availability."
        ),
        **schema,
    }


# Experimental v4.2 wire records. Each builder below binds its field sets,
# enums, patterns and bounds to the module that defines the record, and imports
# that module only when it runs. Cross-field rules, signatures, digests over the
# payload and ring or tree arithmetic stay in the module's strict parser.

_EXPERIMENTAL_COMMENT: Final = (
    "Experimental private-learning schema; it may change in a minor "
    "release until general availability."
)
_PYTHON_END_ANCHOR: Final = "\\Z"


def _pattern(regex: re.Pattern[str]) -> str:
    # Module regexes are written for ``fullmatch`` and end in ``\Z``; JSON
    # Schema patterns search, so anchor both ends without allowing a newline.
    source = regex.pattern
    if (
        not source.endswith(_PYTHON_END_ANCHOR)
        or _PYTHON_END_ANCHOR in source[: -len(_PYTHON_END_ANCHOR)]
        or source.startswith("^")
    ):
        raise PrivateTrainingSchemaError("experimental schema pattern drifted")
    return "^" + source[: -len(_PYTHON_END_ANCHOR)] + r"(?![\s\S])"


def _matching(regex: re.Pattern[str]) -> dict[str, Any]:
    return {"type": "string", "pattern": _pattern(regex)}


def _digest_reference() -> dict[str, Any]:
    return {"type": "string", "pattern": _DIGEST_PATTERN}


def _or_null(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _integer(minimum: int, maximum: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": minimum, "maximum": maximum}


def _positive_number(maximum: float) -> dict[str, Any]:
    return {"type": "number", "exclusiveMinimum": 0, "maximum": maximum}


def _member(kind: Any, allowed: Any = None) -> dict[str, Any]:
    if allowed is None:
        return {"type": "string", "enum": [item.value for item in kind]}
    return {"type": "string", "enum": sorted(kind(item).value for item in allowed)}


def _unique_list(
    items: dict[str, Any], *, min_items: int, max_items: int | None = None
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "array",
        "minItems": min_items,
        "uniqueItems": True,
        "items": items,
    }
    if max_items is not None:
        schema["maxItems"] = max_items
    return schema


def _members(
    kind: Any, *, required: Any = (), complete: bool = False
) -> dict[str, Any]:
    schema = _unique_list(
        _member(kind), min_items=len(kind) if complete else 1, max_items=len(kind)
    )
    contains = sorted(item.value for item in required)
    if contains:
        schema["allOf"] = [{"contains": {"const": value}} for value in contains]
    return schema


def _closed_record(
    fields: frozenset[str], properties: dict[str, Any], record: str
) -> dict[str, Any]:
    if set(properties) != set(fields):
        raise PrivateTrainingSchemaError(f"{record} schema fields drifted")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(fields),
        "properties": properties,
    }


def _wire_record(
    name: str,
    version: str,
    fields: frozenset[str],
    properties: dict[str, Any],
    *,
    definitions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if "schema_version" not in fields:
        raise PrivateTrainingSchemaError(f"{name} schema fields drifted")
    schema = {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:{name}:{version}",
        "$comment": _EXPERIMENTAL_COMMENT,
        **_closed_record(
            fields,
            {"schema_version": {"type": "string", "const": version}, **properties},
            name,
        ),
    }
    if definitions:
        schema["$defs"] = definitions
    return schema


def build_federated_client_capabilities_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for client capability envelopes.

    The schema follows ``FederatedClientCapabilities`` in
    :mod:`openmed.training.federated.capabilities`: the content-free envelope
    a site sends before it is enrolled.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import capabilities as module
    from openmed.training.federated import protocol

    name = "federated_client_capabilities"
    limits = _closed_record(
        module._LIMIT_FIELDS,
        {
            "minimum_group_size": _integer(
                DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE,
                module.MAX_FEDERATED_MINIMUM_GROUP_SIZE,
            ),
            "requires_clipping": {"type": "boolean"},
            "requires_dp_noise": {"type": "boolean"},
            "max_epsilon": _or_null(_positive_number(module.MAX_FEDERATED_EPSILON)),
            "max_delta": _or_null(_positive_number(module.MAX_FEDERATED_DELTA)),
        },
        name,
    )
    return _wire_record(
        name,
        module.FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION,
        module._FIELDS,
        {
            "protocol_versions": _unique_list(
                _matching(module._PROTOCOL_VERSION),
                min_items=1,
                max_items=module._MAX_PROTOCOL_VERSIONS,
            ),
            "mechanisms": _members(
                protocol.FederatedMechanism,
                required=protocol.REQUIRED_FEDERATED_MECHANISMS,
            ),
            "training_backends": _members(module.FederatedTrainingBackend),
            "adapter_formats": _members(module.FederatedAdapterFormat),
            "resource_class": _member(module.FederatedResourceClass),
            "deterministic_kernels": {"type": "boolean"},
            "example_count_band": _member(module.FederatedExampleCountBand),
            "privacy_limits": limits,
        },
    )


def build_federated_protocol_profile_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for federated protocol profiles.

    The schema follows ``FederatedProtocolProfile`` in
    :mod:`openmed.training.federated.protocol`.
    Mechanism prerequisites stay in the Python validator.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import protocol as module
    from openmed.training.federated_schedule import FEDERATED_SCHEDULE_PHASES

    return _wire_record(
        "federated_protocol_profile",
        module.FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION,
        module._FIELDS,
        {
            "protocol_version": {
                "type": "string",
                "enum": sorted(module.SUPPORTED_FEDERATED_PROTOCOL_VERSIONS),
            },
            "mechanisms": _members(
                module.FederatedMechanism,
                required=module.REQUIRED_FEDERATED_MECHANISMS,
            ),
            "round_phases": {
                "type": "array",
                "const": [phase.value for phase in FEDERATED_SCHEDULE_PHASES],
            },
            "trust_assumptions": _members(
                module.FederatedTrustAssumption, complete=True
            ),
            "threats": _members(module.FederatedThreat, complete=True),
        },
    )


def _ring_bits() -> dict[str, Any]:
    from openmed.training.federated import secure_shares as module

    return {
        **_integer(
            module.MIN_SECURE_AGGREGATION_MODULUS_BITS,
            module.MAX_SECURE_AGGREGATION_MODULUS_BITS,
        ),
        "multipleOf": 8,
    }


def _roster_list(regex: re.Pattern[str], *, min_items: int) -> dict[str, Any]:
    from openmed.training.federated import secure_shares as module

    return _unique_list(
        _matching(regex),
        min_items=min_items,
        max_items=module.MAX_SECURE_AGGREGATION_PARTICIPANTS,
    )


def build_federated_secure_aggregation_parameters_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for secure-aggregation parameters.

    The schema follows ``SecureAggregationParameters`` in
    :mod:`openmed.training.federated.secure_shares`.
    The threshold never exceeding ``max_participants`` stays in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import secure_shares as module

    participants = module.MAX_SECURE_AGGREGATION_PARTICIPANTS
    return _wire_record(
        "federated_secure_aggregation_parameters",
        module.SECURE_AGGREGATION_PARAMETERS_SCHEMA_VERSION,
        module._PARAMETER_FIELDS,
        {
            "round_id": _digest_reference(),
            "suite": _member(module.SecureAggregationSuite),
            "modulus_bits": _ring_bits(),
            "vector_length": _integer(1, module.MAX_SECURE_AGGREGATION_VECTOR_LENGTH),
            "threshold": _integer(2, participants),
            "max_participants": _integer(2, participants),
        },
    )


def build_federated_masking_key_advertisement_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for masking-key advertisements.

    The schema follows ``MaskingKeyAdvertisement`` in
    :mod:`openmed.training.federated.secure_shares`.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import secure_shares as module

    return _wire_record(
        "federated_masking_key_advertisement",
        module.MASKING_KEY_ADVERTISEMENT_SCHEMA_VERSION,
        module._ADVERTISEMENT_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "participant_id": _matching(module._PARTICIPANT),
            "masking_key": _matching(module._KEY_HEX),
        },
    )


def build_federated_masking_roster_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for masking rosters.

    The schema follows ``MaskingRoster`` in
    :mod:`openmed.training.federated.secure_shares`.
    Sorted order, one key per participant and the roster meeting the round's
    threshold stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import secure_shares as module

    return _wire_record(
        "federated_masking_roster",
        module.MASKING_ROSTER_SCHEMA_VERSION,
        module._ROSTER_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "participants": _roster_list(module._PARTICIPANT, min_items=0),
            "masking_keys": _roster_list(module._KEY_HEX, min_items=0),
        },
    )


def build_federated_masked_update_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for masked updates.

    The schema follows the canonical JSON of
    :class:`~openmed.training.federated.secure_shares.MaskedUpdate`, whose
    ``values`` are base64 little-endian ring residues. The decoded length and
    the canonical byte encoding stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import secure_shares as module

    return _wire_record(
        "federated_masked_update",
        module.MASKED_UPDATE_SCHEMA_VERSION,
        module._UPDATE_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "roster_digest": _digest_reference(),
            "participant_id": _matching(module._PARTICIPANT),
            "self_mask_commitment": _digest_reference(),
            "modulus_bits": _ring_bits(),
            "values": {"type": "string", "minLength": 1, "pattern": _BASE64_PATTERN},
        },
    )


def build_federated_unmask_request_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for unmask requests.

    The schema follows ``UnmaskRequest`` in
    :mod:`openmed.training.federated.secure_shares`.
    Sorted order and disjoint survivor and dropped sets stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import secure_shares as module

    return _wire_record(
        "federated_unmask_request",
        module.UNMASK_REQUEST_SCHEMA_VERSION,
        module._REQUEST_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "roster_digest": _digest_reference(),
            "survivors": _roster_list(module._PARTICIPANT, min_items=1),
            "dropped": _roster_list(module._PARTICIPANT, min_items=0),
        },
    )


def build_federated_self_mask_reveal_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for self-mask reveals.

    The schema follows ``SelfMaskReveal`` in
    :mod:`openmed.training.federated.secure_shares`.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import secure_shares as module

    return _wire_record(
        "federated_self_mask_reveal",
        module.SELF_MASK_REVEAL_SCHEMA_VERSION,
        module._REVEAL_FIELDS,
        {
            "request_digest": _digest_reference(),
            "participant_id": _matching(module._PARTICIPANT),
            "self_mask_seed": _matching(module._KEY_HEX),
        },
    )


def build_federated_share_key_advertisement_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for share-key advertisements.

    The schema follows ``ShareKeyAdvertisement`` in
    :mod:`openmed.training.federated.dropout_recovery`.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import dropout_recovery as module

    return _wire_record(
        "federated_share_key_advertisement",
        module.SHARE_KEY_ADVERTISEMENT_SCHEMA_VERSION,
        module._ADVERTISEMENT_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "participant_id": _matching(module._PARTICIPANT),
            "share_key": _matching(module._KEY_HEX),
        },
    )


def build_federated_recovery_roster_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for dropout-recovery rosters.

    The schema follows ``RecoveryRoster`` in
    :mod:`openmed.training.federated.dropout_recovery`.
    Sorted order, one key of each kind per participant and keys unique across
    both lists stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import dropout_recovery as module

    return _wire_record(
        "federated_recovery_roster",
        module.RECOVERY_ROSTER_SCHEMA_VERSION,
        module._ROSTER_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "participants": _roster_list(module._PARTICIPANT, min_items=1),
            "masking_keys": _roster_list(module._KEY_HEX, min_items=1),
            "share_keys": _roster_list(module._KEY_HEX, min_items=1),
        },
    )


def build_federated_encrypted_share_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for encrypted Shamir share pairs.

    The schema follows ``EncryptedShare`` in
    :mod:`openmed.training.federated.dropout_recovery`.
    A sender never addressing itself stays in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import dropout_recovery as module

    return _wire_record(
        "federated_encrypted_share",
        module.ENCRYPTED_SHARE_SCHEMA_VERSION,
        module._ENCRYPTED_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "roster_digest": _digest_reference(),
            "sender": _matching(module._PARTICIPANT),
            "recipient": _matching(module._PARTICIPANT),
            "ciphertext": {"type": "string", "minLength": 1, "maxLength": 4096},
        },
    )


def build_federated_recovery_share_reveal_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for dropout-recovery share reveals.

    The schema follows ``RecoveryShareReveal`` in
    :mod:`openmed.training.federated.dropout_recovery`.
    Owner order, field range and never revealing both shares of one member
    stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import dropout_recovery, secure_shares

    module = dropout_recovery
    pairs = {
        "type": "array",
        "maxItems": secure_shares.MAX_SECURE_AGGREGATION_PARTICIPANTS,
        "items": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "prefixItems": [
                _matching(module._PARTICIPANT),
                _matching(module._SHARE_HEX),
            ],
            "items": False,
        },
    }
    return _wire_record(
        "federated_recovery_share_reveal",
        module.RECOVERY_SHARE_REVEAL_SCHEMA_VERSION,
        module._REVEAL_FIELDS,
        {
            "request_digest": _digest_reference(),
            "participant_id": _matching(module._PARTICIPANT),
            "self_mask_shares": pairs,
            "masking_shares": copy.deepcopy(pairs),
        },
    )


def _leaf_proof() -> dict[str, Any]:
    from openmed.training.federated import aggregate_commitment as module

    return _closed_record(
        module._PROOF_FIELDS,
        {
            "index": _integer(0, module.MAX_AGGREGATE_COMMITMENT_LEAVES - 1),
            "key": _matching(module._HASH_HEX),
            "update_digest": _digest_reference(),
            "path": {
                "type": "array",
                "maxItems": module._MAX_PATH,
                "items": _matching(module._HASH_HEX),
            },
        },
        "aggregate_commitment_leaf",
    )


def build_federated_aggregate_commitment_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for aggregate commitments.

    The schema follows ``AggregateCommitment`` in
    :mod:`openmed.training.federated.aggregate_commitment`.
    ``accepted_count`` never exceeding ``roster_size`` stays in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import aggregate_commitment as module

    leaves = module.MAX_AGGREGATE_COMMITMENT_LEAVES
    return _wire_record(
        "federated_aggregate_commitment",
        module.AGGREGATE_COMMITMENT_SCHEMA_VERSION,
        module._COMMITMENT_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "roster_digest": _digest_reference(),
            "aggregate_digest": _digest_reference(),
            "roster_size": _integer(1, leaves),
            "accepted_count": _integer(1, leaves),
            "merkle_root": _digest_reference(),
        },
    )


def build_federated_aggregate_inclusion_receipt_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for aggregate inclusion receipts.

    The schema follows ``AggregateInclusionReceipt`` in
    :mod:`openmed.training.federated.aggregate_commitment`.
    The audit path is checked against the commitment root in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import aggregate_commitment as module

    return _wire_record(
        "federated_aggregate_inclusion_receipt",
        module.AGGREGATE_INCLUSION_RECEIPT_SCHEMA_VERSION,
        module._INCLUSION_FIELDS,
        {
            "commitment_digest": _digest_reference(),
            "leaf": {"$ref": "#/$defs/leaf_proof"},
        },
        definitions={"leaf_proof": _leaf_proof()},
    )


def build_federated_aggregate_exclusion_receipt_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for aggregate exclusion receipts.

    The schema follows ``AggregateExclusionReceipt`` in
    :mod:`openmed.training.federated.aggregate_commitment`.
    At least one neighbour, and the neighbours bracketing the key, stay in
    Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import aggregate_commitment as module

    neighbour = _or_null({"$ref": "#/$defs/leaf_proof"})
    return _wire_record(
        "federated_aggregate_exclusion_receipt",
        module.AGGREGATE_EXCLUSION_RECEIPT_SCHEMA_VERSION,
        module._EXCLUSION_FIELDS,
        {
            "commitment_digest": _digest_reference(),
            "key": _matching(module._HASH_HEX),
            "left": neighbour,
            "right": copy.deepcopy(neighbour),
        },
        definitions={"leaf_proof": _leaf_proof()},
    )


def build_federated_fixed_point_codec_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for fixed-point codecs.

    The schema follows ``FixedPointCodec`` in
    :mod:`openmed.training.federated.fixed_point`.
    The ring-wrap proof, the coordinate bound against the clipping norm and
    the noise headroom against the ring stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import fixed_point as module
    from openmed.training.federated import secure_shares

    parameter = build_federated_update_metadata_schema()["properties"]["parameters"]
    if set(parameter["items"]["properties"]) != module._LAYOUT_FIELDS:
        raise PrivateTrainingSchemaError("fixed-point codec schema fields drifted")
    parameter["maxItems"] = module.MAX_FIXED_POINT_LAYOUT_PARAMETERS
    bound = _positive_number(module.MAX_FIXED_POINT_COORDINATE_BOUND)
    return _wire_record(
        "federated_fixed_point_codec",
        module.FIXED_POINT_CODEC_SCHEMA_VERSION,
        module._CODEC_FIELDS,
        {
            "parameters_digest": _digest_reference(),
            "modulus_bits": _ring_bits(),
            "max_participants": _integer(
                1, secure_shares.MAX_SECURE_AGGREGATION_PARTICIPANTS
            ),
            "layout": parameter,
            "fractional_bits": _integer(0, module.MAX_FIXED_POINT_FRACTIONAL_BITS),
            "coordinate_bound": bound,
            "clipping_norm": _or_null(dict(bound)),
            "rounding": _member(module.FixedPointRounding),
            "range_policy": _member(module.FixedPointRangePolicy),
            "noise_headroom": _integer(
                0, 1 << secure_shares.MAX_SECURE_AGGREGATION_MODULUS_BITS
            ),
            "signed_encoding": {
                "type": "string",
                "const": module.FIXED_POINT_SIGNED_ENCODING,
            },
        },
    )


def _public_keys() -> dict[str, Any]:
    from openmed.training.federated import identity as module

    return _closed_record(
        frozenset({"signing_key", "agreement_key"}),
        {
            "signing_key": _matching(module._KEY_HEX),
            "agreement_key": _matching(module._KEY_HEX),
        },
        "federated_public_keys",
    )


def _timestamp() -> dict[str, Any]:
    from openmed.training.federated import identity as module

    return _integer(0, module._MAX_TIMESTAMP - 1)


def _protocol_version_label() -> dict[str, Any]:
    return {"type": "string", "pattern": r"^[\x00-\x7f]{1,16}(?![\s\S])"}


def _identity_request() -> dict[str, Any]:
    from openmed.training.federated import identity as module

    return _closed_record(
        module._REQUEST_FIELDS,
        {
            "schema_version": {
                "type": "string",
                "const": module.FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION,
            },
            "event": _member(module.FederatedIdentityEvent, module._REQUEST_EVENTS),
            "role": _member(module.FederatedParticipantRole),
            "enrollment_id": _or_null(_matching(module._ENROLLMENT_ID)),
            "public_keys": _public_keys(),
            "previous_key_id": _or_null(_digest_reference()),
            "capabilities_digest": _or_null(_digest_reference()),
            "protocol_profile_digest": _or_null(_digest_reference()),
            "nonce": _matching(module._NONCE_HEX),
            "signatures": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": _matching(module._SIGNATURE_HEX),
            },
        },
        "federated_identity_request",
    )


def _identity_record() -> dict[str, Any]:
    from openmed.training.federated import identity as module

    return _closed_record(
        module._RECORD_FIELDS,
        {
            "schema_version": {
                "type": "string",
                "const": module.FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION,
            },
            "sequence": _timestamp(),
            "previous_digest": _digest_reference(),
            "event": _member(module.FederatedIdentityEvent),
            "enrollment_id": _matching(module._ENROLLMENT_ID),
            "role": _member(module.FederatedParticipantRole),
            "request": _or_null({"$ref": "#/$defs/identity_request"}),
            "reason": _or_null(_member(module.FederatedRevocationReason)),
            "issued_at": _timestamp(),
            "not_after": _or_null(_timestamp()),
            "authority_key_id": _digest_reference(),
            "signature": _matching(module._SIGNATURE_HEX),
        },
        "federated_identity_record",
    )


def _identity_document(name: str, version: str, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": f"urn:openmed:training:{name}:{version}",
        "$comment": _EXPERIMENTAL_COMMENT,
        **body,
    }


def build_federated_identity_request_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for participant identity requests.

    The schema follows ``FederatedIdentityRequest`` in
    :mod:`openmed.training.federated.identity`.
    Which fields each event needs, and the signatures, stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import identity as module

    return _identity_document(
        "federated_identity_request",
        module.FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION,
        _identity_request(),
    )


def build_federated_identity_record_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for identity-ledger records.

    The schema follows ``FederatedIdentityRecord`` in
    :mod:`openmed.training.federated.identity`.
    Event-specific fields, lifetimes, the hash chain and the authority
    signature stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import identity as module

    return {
        **_identity_document(
            "federated_identity_record",
            module.FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION,
            _identity_record(),
        ),
        "$defs": {"identity_request": _identity_request()},
    }


def build_federated_identity_ledger_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for identity ledgers.

    The schema follows ``FederatedIdentityLedger.to_dict`` in
    :mod:`openmed.training.federated.identity`.
    Verifying the records against the pinned authority stays in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import identity as module

    version = module.FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION
    return {
        **_identity_document(
            "federated_identity_ledger",
            version,
            _closed_record(
                _IDENTITY_LEDGER_FIELDS,
                {
                    "schema_version": {"type": "string", "const": version},
                    "authority": _public_keys(),
                    "records": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/identity_record"},
                    },
                },
                "federated_identity_ledger",
            ),
        ),
        "$defs": {
            "identity_record": _identity_record(),
            "identity_request": _identity_request(),
        },
    }


def build_federated_round_credential_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for round credentials.

    The schema follows ``FederatedRoundCredential`` in
    :mod:`openmed.training.federated.identity`.
    The capability digest presence per role, the lifetime, ephemeral keys
    and the signature stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import identity as module

    return _wire_record(
        "federated_round_credential",
        module.FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION,
        module._CREDENTIAL_FIELDS,
        {
            "round_id": _digest_reference(),
            "enrollment_id": _matching(module._ENROLLMENT_ID),
            "role": _member(module.FederatedParticipantRole),
            "site_key_id": _digest_reference(),
            "round_keys": _public_keys(),
            "protocol_version": _protocol_version_label(),
            "protocol_profile_digest": _digest_reference(),
            "capabilities_digest": _or_null(_digest_reference()),
            "issued_at": _timestamp(),
            "not_after": _timestamp(),
            "signature": _matching(module._SIGNATURE_HEX),
        },
    )


def build_federated_envelope_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for signed transport envelopes.

    The schema follows the canonical JSON of
    :class:`~openmed.training.federated.transport.FederatedEnvelope`, whose
    ``payload`` is base64. The validity window, the payload digest and size,
    the canonical encoding and the signature stay in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training.federated import identity
    from openmed.training.federated import transport as module

    sequence = _integer(0, module._MAX_SEQUENCE - 1)
    return _wire_record(
        "federated_envelope",
        module.FEDERATED_ENVELOPE_SCHEMA_VERSION,
        module._FIELDS,
        {
            "protocol_version": _protocol_version_label(),
            "protocol_profile_digest": _digest_reference(),
            "round_id": _digest_reference(),
            "sender": _matching(identity._PSEUDONYM),
            "recipient": {
                "anyOf": [
                    {"type": "string", "const": module.FEDERATED_BROADCAST_RECIPIENT},
                    _matching(identity._PSEUDONYM),
                ]
            },
            "message_type": _matching(module._MESSAGE_TYPE),
            "sequence": sequence,
            "nonce": _matching(module._NONCE_HEX),
            "issued_at": copy.deepcopy(sequence),
            "expires_at": copy.deepcopy(sequence),
            "payload_digest": _digest_reference(),
            "payload": {"type": "string", "pattern": _BASE64_PATTERN},
            "signature": _matching(module._SIGNATURE_HEX),
        },
    )


def build_federated_label_coverage_declaration_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for label coverage declarations.

    The schema follows ``FederatedLabelCoverageDeclaration`` in
    :mod:`openmed.training.federated_label_coverage`.
    Checking the labels against the round's label schema stays in Python.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training import federated_label_coverage as module

    labels = sorted(module._COVERABLE_LABELS)
    return _wire_record(
        "federated_label_coverage_declaration",
        module.FEDERATED_LABEL_COVERAGE_SCHEMA_VERSION,
        module._DECLARATION_FIELDS,
        {
            "labels": _unique_list(
                {"type": "string", "enum": labels},
                min_items=1,
                max_items=len(labels),
            ),
            "guideline_digest": _digest_reference(),
            "text_form": _member(module.FederatedTextForm),
        },
    )


def build_federated_holdout_evidence_schema() -> dict[str, Any]:
    """Build the experimental JSON Schema for site holdout-split evidence.

    The schema follows ``SiteHoldoutEvidence`` in
    :mod:`openmed.training.federated_holdout_split`: the only split artifact a
    site exports.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping.
    """

    from openmed.training import federated_holdout_split as module

    return _wire_record(
        "federated_holdout_evidence",
        module.FEDERATED_HOLDOUT_EVIDENCE_SCHEMA_VERSION,
        module._EVIDENCE_KEYS,
        {
            "commitment_digest": _digest_reference(),
            "holdout_patient_count_band": _member(module.HoldoutPatientCountBand),
            "train_patient_count_band": _member(module.HoldoutPatientCountBand),
        },
    )


PRIVATE_TRAINING_SCHEMA_BUILDERS: Final[Mapping[str, Callable[[], dict[str, Any]]]] = (
    MappingProxyType(
        {
            "federated_round_lifecycle": build_federated_round_lifecycle_schema,
            "federated_round_schedule": build_federated_round_schedule_schema,
            "federated_round_status": build_federated_round_status_schema,
            "federated_update_metadata": build_federated_update_metadata_schema,
            "federated_aggregate_metric": build_federated_aggregate_metric_schema,
        }
    )
)
"""The stable catalog released in v3.1, rendered by default."""


EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS: Final[
    Mapping[str, Callable[[], dict[str, Any]]]
] = MappingProxyType(
    {
        "federated_round_schedule_v2": build_federated_round_schedule_v2_schema,
        "federated_contribution_floor_policy": (
            build_federated_contribution_floor_policy_schema
        ),
        "federated_contribution_declaration": (
            build_federated_contribution_declaration_schema
        ),
        "federated_round_manifest": build_federated_round_manifest_schema,
        "federated_client_capabilities": build_federated_client_capabilities_schema,
        "federated_protocol_profile": build_federated_protocol_profile_schema,
        "federated_secure_aggregation_parameters": (
            build_federated_secure_aggregation_parameters_schema
        ),
        "federated_masking_key_advertisement": (
            build_federated_masking_key_advertisement_schema
        ),
        "federated_masking_roster": build_federated_masking_roster_schema,
        "federated_masked_update": build_federated_masked_update_schema,
        "federated_unmask_request": build_federated_unmask_request_schema,
        "federated_self_mask_reveal": build_federated_self_mask_reveal_schema,
        "federated_share_key_advertisement": (
            build_federated_share_key_advertisement_schema
        ),
        "federated_recovery_roster": build_federated_recovery_roster_schema,
        "federated_encrypted_share": build_federated_encrypted_share_schema,
        "federated_recovery_share_reveal": build_federated_recovery_share_reveal_schema,
        "federated_aggregate_commitment": build_federated_aggregate_commitment_schema,
        "federated_aggregate_inclusion_receipt": (
            build_federated_aggregate_inclusion_receipt_schema
        ),
        "federated_aggregate_exclusion_receipt": (
            build_federated_aggregate_exclusion_receipt_schema
        ),
        "federated_fixed_point_codec": build_federated_fixed_point_codec_schema,
        "federated_identity_request": build_federated_identity_request_schema,
        "federated_identity_record": build_federated_identity_record_schema,
        "federated_identity_ledger": build_federated_identity_ledger_schema,
        "federated_round_credential": build_federated_round_credential_schema,
        "federated_envelope": build_federated_envelope_schema,
        "federated_label_coverage_declaration": (
            build_federated_label_coverage_declaration_schema
        ),
        "federated_holdout_evidence": build_federated_holdout_evidence_schema,
    }
)
"""Experimental private-learning schemas, kept out of the stable catalog render."""


class PrivateTrainingSchemaError(ValueError):
    """Raised when an unknown private-training schema is requested."""


PRIVATE_TRAINING_SCHEMA_OWNER: Final = "private-learning"
"""Owner recorded for every private-training schema contract."""


@dataclass(frozen=True, slots=True)
class PrivateTrainingSchemaRegistration:
    """Registry metadata for one cataloged private-training schema.

    Attributes:
        schema_id: The released ``$id`` the builder emits.
        declared_version: The ``schema_version`` constant records declare.
        stability: ``stable`` for the v3.1 catalog, ``experimental`` for new
            private-learning schemas.
        legacy_ids: Earlier ``$id`` values that still resolve to the schema.
    """

    schema_id: str
    declared_version: str
    stability: str
    legacy_ids: tuple[str, ...] = ()


def _registration(name: str, version: str) -> PrivateTrainingSchemaRegistration:
    return PrivateTrainingSchemaRegistration(
        schema_id=f"urn:openmed:training:{name}:{version}",
        declared_version=version,
        stability="stable",
    )


def _experimental_registration(
    name: str, version: str
) -> PrivateTrainingSchemaRegistration:
    return PrivateTrainingSchemaRegistration(
        schema_id=f"urn:openmed:training:{name}:{version}",
        declared_version=version,
        stability="experimental",
    )


# The ids and versions are spelled out rather than derived from the builders,
# so a builder whose ``$id`` or version changes without a matching
# registration fails the catalog agreement check.
PRIVATE_TRAINING_SCHEMA_REGISTRATIONS: Final[
    Mapping[str, PrivateTrainingSchemaRegistration]
] = MappingProxyType(
    {
        "federated_round_lifecycle": _registration(
            "federated_round_lifecycle", "openmed.training.federated_round.v1"
        ),
        "federated_round_schedule": _registration(
            "federated_round_schedule", "openmed.training.federated_schedule.v1"
        ),
        "federated_round_status": _registration(
            "federated_round_status", "openmed.training.federated_status.v1"
        ),
        "federated_update_metadata": _registration(
            "federated_update_metadata",
            "openmed.training.federated_update_metadata.v1",
        ),
        "federated_aggregate_metric": _registration(
            "federated_aggregate_metric", "openmed.training.federated_metric.v1"
        ),
        # Private-learning schemas added in v4.2 are experimental. Their ids
        # are spelled out because they do not follow the catalog-name form
        # that ``_registration`` derives.
        "federated_round_schedule_v2": PrivateTrainingSchemaRegistration(
            schema_id=(
                "urn:openmed:training:federated_round_schedule:"
                "openmed.training.federated_schedule.v2"
            ),
            declared_version="openmed.training.federated_schedule.v2",
            stability="experimental",
        ),
        "federated_contribution_floor_policy": PrivateTrainingSchemaRegistration(
            schema_id=(
                "urn:openmed:training:federated_contribution_floor_policy:"
                "openmed.training.federated_contribution_floor_policy.v1"
            ),
            declared_version="openmed.training.federated_contribution_floor_policy.v1",
            stability="experimental",
        ),
        "federated_contribution_declaration": PrivateTrainingSchemaRegistration(
            schema_id=(
                "urn:openmed:training:federated_contribution_declaration:"
                "openmed.training.federated_contribution.v1"
            ),
            declared_version="openmed.training.federated_contribution.v1",
            stability="experimental",
        ),
        "federated_round_manifest": PrivateTrainingSchemaRegistration(
            schema_id=(
                "urn:openmed:training:federated_round_manifest:"
                "openmed.training.federated.round_manifest.v1"
            ),
            declared_version="openmed.training.federated.round_manifest.v1",
            stability="experimental",
        ),
        # Experimental v4.2 wire records whose ids follow the catalog-name form.
        "federated_client_capabilities": _experimental_registration(
            "federated_client_capabilities",
            "openmed.training.federated.client_capabilities.v1",
        ),
        "federated_protocol_profile": _experimental_registration(
            "federated_protocol_profile",
            "openmed.training.federated.protocol_profile.v1",
        ),
        "federated_secure_aggregation_parameters": _experimental_registration(
            "federated_secure_aggregation_parameters",
            "openmed.training.federated.secure_aggregation_parameters.v1",
        ),
        "federated_masking_key_advertisement": _experimental_registration(
            "federated_masking_key_advertisement",
            "openmed.training.federated.masking_key_advertisement.v1",
        ),
        "federated_masking_roster": _experimental_registration(
            "federated_masking_roster", "openmed.training.federated.masking_roster.v1"
        ),
        "federated_masked_update": _experimental_registration(
            "federated_masked_update", "openmed.training.federated.masked_update.v1"
        ),
        "federated_unmask_request": _experimental_registration(
            "federated_unmask_request", "openmed.training.federated.unmask_request.v1"
        ),
        "federated_self_mask_reveal": _experimental_registration(
            "federated_self_mask_reveal",
            "openmed.training.federated.self_mask_reveal.v1",
        ),
        "federated_share_key_advertisement": _experimental_registration(
            "federated_share_key_advertisement",
            "openmed.training.federated.share_key_advertisement.v1",
        ),
        "federated_recovery_roster": _experimental_registration(
            "federated_recovery_roster", "openmed.training.federated.recovery_roster.v1"
        ),
        "federated_encrypted_share": _experimental_registration(
            "federated_encrypted_share", "openmed.training.federated.encrypted_share.v1"
        ),
        "federated_recovery_share_reveal": _experimental_registration(
            "federated_recovery_share_reveal",
            "openmed.training.federated.recovery_share_reveal.v1",
        ),
        "federated_aggregate_commitment": _experimental_registration(
            "federated_aggregate_commitment",
            "openmed.training.federated.aggregate_commitment.v1",
        ),
        "federated_aggregate_inclusion_receipt": _experimental_registration(
            "federated_aggregate_inclusion_receipt",
            "openmed.training.federated.aggregate_inclusion_receipt.v1",
        ),
        "federated_aggregate_exclusion_receipt": _experimental_registration(
            "federated_aggregate_exclusion_receipt",
            "openmed.training.federated.aggregate_exclusion_receipt.v1",
        ),
        "federated_fixed_point_codec": _experimental_registration(
            "federated_fixed_point_codec",
            "openmed.training.federated.fixed_point_codec.v1",
        ),
        "federated_identity_request": _experimental_registration(
            "federated_identity_request",
            "openmed.training.federated.identity_request.v1",
        ),
        "federated_identity_record": _experimental_registration(
            "federated_identity_record", "openmed.training.federated.identity_record.v1"
        ),
        "federated_identity_ledger": _experimental_registration(
            "federated_identity_ledger", "openmed.training.federated.identity_ledger.v1"
        ),
        "federated_round_credential": _experimental_registration(
            "federated_round_credential",
            "openmed.training.federated.round_credential.v1",
        ),
        "federated_envelope": _experimental_registration(
            "federated_envelope", "openmed.training.federated.envelope.v1"
        ),
        "federated_label_coverage_declaration": _experimental_registration(
            "federated_label_coverage_declaration",
            "openmed.training.federated_label_coverage.v1",
        ),
        "federated_holdout_evidence": _experimental_registration(
            "federated_holdout_evidence",
            "openmed.training.federated_holdout_split.evidence.v1",
        ),
    }
)

_LABEL_MAJOR_RE: Final = re.compile(r"v(?:0|[1-9][0-9]{0,3})")


def build_private_training_schemas(
    *, include_experimental: bool = False
) -> dict[str, Any]:
    """Build every private-training schema as a fresh catalog mapping.

    Args:
        include_experimental: Also include the experimental schemas in
            :data:`EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS`. The default
            catalog is the stable one and is unchanged by experimental work.

    Returns:
        A new mapping from stable catalog name to schema. Mutating one entry
        cannot affect a later export.
    """

    builders = dict(PRIVATE_TRAINING_SCHEMA_BUILDERS)
    if include_experimental is True:
        builders.update(EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS)
    return {name: builder() for name, builder in builders.items()}


def render_private_training_schemas(*, include_experimental: bool = False) -> str:
    """Render the catalog as byte-stable compact JSON.

    Args:
        include_experimental: Also render the experimental schemas.
    """

    return json.dumps(
        build_private_training_schemas(include_experimental=include_experimental),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def build_schema(name: str) -> dict[str, Any]:
    """Build one cataloged schema by its stable name.

    Args:
        name: Catalog key, for example ``federated_round_lifecycle`` or the
            experimental ``federated_round_manifest``.

    Returns:
        A fresh JSON-compatible Draft 2020-12 schema mapping.

    Raises:
        PrivateTrainingSchemaError: If the name is not part of the catalog.
    """

    if type(name) is str and name in PRIVATE_TRAINING_SCHEMA_BUILDERS:
        return PRIVATE_TRAINING_SCHEMA_BUILDERS[name]()
    if type(name) is str and name in EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS:
        return EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS[name]()
    expected = ", ".join(sorted(_all_builders()))
    raise PrivateTrainingSchemaError(
        f"unknown private-training schema; expected one of: {expected}"
    )


def render_schema(name: str) -> str:
    """Render one cataloged schema as byte-stable compact JSON."""

    return json.dumps(
        build_schema(name),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _all_builders() -> dict[str, Callable[[], dict[str, Any]]]:
    return {
        **PRIVATE_TRAINING_SCHEMA_BUILDERS,
        **EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    }


def _checked_registrations() -> Mapping[str, PrivateTrainingSchemaRegistration]:
    if set(_all_builders()) != set(PRIVATE_TRAINING_SCHEMA_REGISTRATIONS):
        raise PrivateTrainingSchemaError(
            "private-training schema catalog and registrations disagree"
        )
    return PRIVATE_TRAINING_SCHEMA_REGISTRATIONS


def register_schema_contracts(registry: SchemaContractRegistry) -> None:
    """Register every cataloged schema in a schema contract registry.

    Both the stable and the experimental builders are registered. Each
    contract records owner :data:`PRIVATE_TRAINING_SCHEMA_OWNER`, the
    released ``urn:openmed:training:`` id, the declared and semver versions,
    the stability and the builder that emits the schema. The schema
    documents themselves are not changed.

    Args:
        registry: Registry to populate, normally
            :func:`openmed.core.schemas.contract_registry.default_schema_contract_registry`.

    Raises:
        PrivateTrainingSchemaError: If a stable or experimental catalog builder
            has no registration, or a registration has no builder.
        SchemaContractError: If a contract is malformed or already registered.
    """

    from openmed.core.schemas.contract_registry import SchemaContract

    registrations = _checked_registrations()
    for name, builder in _all_builders().items():
        registration = registrations[name]
        registry.register(
            SchemaContract(
                name=name,
                schema_id=registration.schema_id,
                owner=PRIVATE_TRAINING_SCHEMA_OWNER,
                stability=registration.stability,
                declared_version=registration.declared_version,
                kind="code",
                source=f"{__name__}:{builder.__name__}",
                legacy_ids=registration.legacy_ids,
            )
        )


def register_record_migrations(registry: MigratorRegistry) -> None:
    """Register every cataloged schema as a stored-record family.

    Each family is registered at its declared version under its catalog name
    and is identified by the family prefix of its ``schema_version`` label,
    so a later major version is recognised and needs a registered migrator.
    A cataloged schema whose label shares the family prefix of an earlier
    registration, such as ``federated_round_schedule_v2``, is not registered
    as a family of its own: the earlier family already identifies its records
    at the later version, and a second family would make them ambiguous.
    No migration edges exist yet.

    Args:
        registry: Registry to populate, normally
            :func:`openmed.core.record_migrations.default_registry`.

    Raises:
        PrivateTrainingSchemaError: If a catalog builder has no registration,
            or a registration has no builder.
        MigratorRegistrationError: If a family is already registered.
    """

    families: set[str] = set()
    for name, registration in _checked_registrations().items():
        family = registration.declared_version.rsplit(".", 1)[0]
        if family in families:
            continue
        families.add(family)
        registry.register_schema(
            name,
            current_version=registration.declared_version,
            matcher=_VersionFamily(registration.declared_version),
        )


@dataclass(frozen=True, slots=True)
class _VersionFamily:
    """Recognise records whose label version shares one family prefix."""

    declared_version: str

    def __call__(self, record: Mapping[str, Any]) -> bool:
        version = record.get("schema_version")
        prefix = self.declared_version.rsplit(".", 1)[0] + "."
        return (
            type(version) is str
            and version.startswith(prefix)
            and _LABEL_MAJOR_RE.fullmatch(version[len(prefix) :]) is not None
        )


__all__ = [
    "EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS",
    "PRIVATE_TRAINING_SCHEMA_BUILDERS",
    "PRIVATE_TRAINING_SCHEMA_DIALECT",
    "PRIVATE_TRAINING_SCHEMA_OWNER",
    "PRIVATE_TRAINING_SCHEMA_REGISTRATIONS",
    "PrivateTrainingSchemaError",
    "PrivateTrainingSchemaRegistration",
    "build_federated_aggregate_commitment_schema",
    "build_federated_aggregate_exclusion_receipt_schema",
    "build_federated_aggregate_inclusion_receipt_schema",
    "build_federated_aggregate_metric_schema",
    "build_federated_client_capabilities_schema",
    "build_federated_contribution_declaration_schema",
    "build_federated_contribution_floor_policy_schema",
    "build_federated_encrypted_share_schema",
    "build_federated_envelope_schema",
    "build_federated_fixed_point_codec_schema",
    "build_federated_holdout_evidence_schema",
    "build_federated_identity_ledger_schema",
    "build_federated_identity_record_schema",
    "build_federated_identity_request_schema",
    "build_federated_label_coverage_declaration_schema",
    "build_federated_masked_update_schema",
    "build_federated_masking_key_advertisement_schema",
    "build_federated_masking_roster_schema",
    "build_federated_protocol_profile_schema",
    "build_federated_recovery_roster_schema",
    "build_federated_recovery_share_reveal_schema",
    "build_federated_round_credential_schema",
    "build_federated_round_lifecycle_schema",
    "build_federated_round_manifest_schema",
    "build_federated_round_schedule_schema",
    "build_federated_round_schedule_v2_schema",
    "build_federated_round_status_schema",
    "build_federated_secure_aggregation_parameters_schema",
    "build_federated_self_mask_reveal_schema",
    "build_federated_share_key_advertisement_schema",
    "build_federated_unmask_request_schema",
    "build_federated_update_metadata_schema",
    "build_private_training_schemas",
    "build_schema",
    "register_record_migrations",
    "register_schema_contracts",
    "render_private_training_schemas",
    "render_schema",
]
