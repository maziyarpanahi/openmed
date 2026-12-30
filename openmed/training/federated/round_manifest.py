"""Immutable, digest-identified manifests for experimental federated rounds.

A round manifest is the canonical record of what one round runs: the base
model and adapter parameters (as a released :class:`FederatedUpdatePolicy`),
the optimizer, the privacy settings, the cohort policy, the released
:class:`FederatedRoundSchedule` windows, and the aggregate metrics the round is
expected to release. It references the protocol profile, the capability
requirements and the previous round by digest instead of copying them.

A client verifies a manifest against a trusted digest before it runs anything,
and :func:`check_round_executable` refuses to run outside the collecting state
and the update-submission window. Every rejection raises
:class:`FederatedRoundManifestError` with a stable ``code`` and a value-free
message.

The manifest deliberately has no random seed. A published seed for local
noise would let anyone subtract the noise and undo differential privacy.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Final, NoReturn

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.capabilities import (
    MAX_FEDERATED_DELTA,
    MAX_FEDERATED_EPSILON,
    MAX_FEDERATED_MINIMUM_GROUP_SIZE,
    FederatedExampleCountBand,
)
from openmed.training.federated.protocol import (
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schedule import (
    FederatedRoundSchedule,
    FederatedScheduleError,
    FederatedSchedulePhase,
)
from openmed.training.federated_status import DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadataError,
    FederatedUpdatePolicy,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION: Final = (
    "openmed.training.federated.round_manifest.v1"
)
MAX_FEDERATED_ROUND_INDEX: Final = (1 << 31) - 1
MAX_FEDERATED_PARTICIPANTS: Final = 100_000
MAX_FEDERATED_EXPECTED_METRICS: Final = 64

FEDERATED_ROUND_MANIFEST_ERROR_CODES: Final = frozenset(
    {
        "invalid_fields",
        "invalid_json",
        "unsupported_schema",
        "invalid_digest",
        "invalid_round_binding",
        "invalid_update_policy",
        "invalid_optimizer",
        "invalid_privacy",
        "invalid_cohort",
        "invalid_schedule",
        "invalid_metrics",
        "digest_mismatch",
        "profile_mismatch",
        "profile_disallows_mechanism",
        "not_executable_state",
        "outside_submission_window",
    }
)
"""Closed set of stable rejection codes."""

_DOMAIN: Final = b"openmed.training.federated.round_manifest.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_METRIC_ID: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_MAX_JSON_CHARACTERS: Final = 1024 * 1024
_MANIFEST_FIELDS: Final = frozenset(
    {
        "schema_version",
        "federation_ref",
        "round_index",
        "previous_manifest_digest",
        "protocol_profile_digest",
        "capability_requirements_digest",
        "update_policy",
        "optimizer",
        "privacy",
        "cohort",
        "schedule",
        "expected_metrics",
    }
)
_POLICY_FIELDS: Final = frozenset(
    {
        "model_digest",
        "adapter_format",
        "parameters",
        "require_clipped",
        "max_total_elements",
    }
)
_PARAMETER_FIELDS: Final = frozenset({"name", "shape", "dtype"})
_OPTIMIZER_FIELDS: Final = frozenset(
    {"name", "learning_rate", "weight_decay", "local_epochs", "batch_size"}
)
_PRIVACY_FIELDS: Final = frozenset(
    {
        "minimum_group_size",
        "clipping_norm",
        "noise_multiplier",
        "target_epsilon",
        "target_delta",
    }
)
_COHORT_FIELDS: Final = frozenset(
    {"minimum_participants", "maximum_participants", "minimum_example_count_band"}
)


class FederatedRoundManifestError(ValueError, LegacyRootedError):
    """Raised for an invalid manifest without echoing submitted values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_ROUND_MANIFEST_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedOptimizer(str, Enum):
    """Client optimizers a manifest can name."""

    SGD = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedOptimizerSettings:
    """Local optimizer settings every client applies.

    Args:
        name: Optimizer.
        learning_rate: Positive learning rate, at most 1.
        weight_decay: Weight decay between 0 and 1.
        local_epochs: Local epochs per round, 1 to 1,000.
        batch_size: Local batch size, 1 to 65,536.
    """

    name: FederatedOptimizer
    learning_rate: float
    weight_decay: float
    local_epochs: int
    batch_size: int

    def __post_init__(self) -> None:
        if type(self.name) is not FederatedOptimizer:
            _fail("invalid_optimizer", "invalid optimizer")
        object.__setattr__(
            self,
            "learning_rate",
            _number(self.learning_rate, 0.0, 1.0, "invalid_optimizer", False),
        )
        object.__setattr__(
            self,
            "weight_decay",
            _number(self.weight_decay, 0.0, 1.0, "invalid_optimizer", True),
        )
        _integer(self.local_epochs, 1, 1_000, "invalid_optimizer")
        _integer(self.batch_size, 1, 65_536, "invalid_optimizer")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the settings."""

        return {
            "name": self.name.value,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "local_epochs": self.local_epochs,
            "batch_size": self.batch_size,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRoundPrivacy:
    """Privacy settings for one round.

    Args:
        minimum_group_size: Smallest group any release may describe.
        clipping_norm: L2 clipping bound, or ``None`` for no clipping.
        noise_multiplier: Gaussian noise multiplier, or ``None`` for no noise.
            Noise requires clipping.
        target_epsilon: Per-round epsilon target; required with noise.
        target_delta: Per-round delta target; required with noise.
    """

    minimum_group_size: int
    clipping_norm: float | None = None
    noise_multiplier: float | None = None
    target_epsilon: float | None = None
    target_delta: float | None = None

    def __post_init__(self) -> None:
        _integer(
            self.minimum_group_size,
            DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE,
            MAX_FEDERATED_MINIMUM_GROUP_SIZE,
            "invalid_privacy",
        )
        if self.clipping_norm is not None:
            object.__setattr__(
                self,
                "clipping_norm",
                _number(self.clipping_norm, 0.0, 1e6, "invalid_privacy", False),
            )
        if self.noise_multiplier is None:
            if self.target_epsilon is not None or self.target_delta is not None:
                _fail("invalid_privacy", "privacy budget requires noise")
            return
        if self.clipping_norm is None:
            _fail("invalid_privacy", "noise requires clipping")
        for field, maximum in (
            ("noise_multiplier", 1e3),
            ("target_epsilon", MAX_FEDERATED_EPSILON),
            ("target_delta", MAX_FEDERATED_DELTA),
        ):
            value = _number(
                getattr(self, field), 0.0, maximum, "invalid_privacy", False
            )
            object.__setattr__(self, field, value)

    @property
    def mechanisms(self) -> frozenset[FederatedMechanism]:
        """Return the protocol mechanisms these settings use."""

        used = {FederatedMechanism.MINIMUM_GROUP_THRESHOLD}
        if self.clipping_norm is not None:
            used.add(FederatedMechanism.L2_UPDATE_CLIPPING)
        if self.noise_multiplier is not None:
            used.add(FederatedMechanism.GAUSSIAN_DP_NOISE)
        return frozenset(used)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the settings."""

        return {
            "minimum_group_size": self.minimum_group_size,
            "clipping_norm": self.clipping_norm,
            "noise_multiplier": self.noise_multiplier,
            "target_epsilon": self.target_epsilon,
            "target_delta": self.target_delta,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCohortPolicy:
    """Who may contribute to a round, expressed without naming any site.

    Args:
        minimum_participants: Quorum, at least the round's minimum group size.
        maximum_participants: Largest cohort, at most 100,000.
        minimum_example_count_band: Smallest example-count band a client
            needs to enroll.
    """

    minimum_participants: int
    maximum_participants: int
    minimum_example_count_band: FederatedExampleCountBand

    def __post_init__(self) -> None:
        _integer(
            self.minimum_participants, 2, MAX_FEDERATED_PARTICIPANTS, "invalid_cohort"
        )
        _integer(
            self.maximum_participants,
            self.minimum_participants,
            MAX_FEDERATED_PARTICIPANTS,
            "invalid_cohort",
        )
        if type(self.minimum_example_count_band) is not FederatedExampleCountBand:
            _fail("invalid_cohort", "invalid example count band")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the policy."""

        return {
            "minimum_participants": self.minimum_participants,
            "maximum_participants": self.maximum_participants,
            "minimum_example_count_band": self.minimum_example_count_band.value,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRoundManifest:
    """An immutable, canonical record of one federated round.

    Args:
        federation_ref: ``sha256:`` reference of the federation's governing
            record, for example its charter.
        round_index: Zero-based round number within the federation.
        previous_manifest_digest: Digest of the previous round's manifest;
            ``None`` exactly when ``round_index`` is 0.
        protocol_profile_digest: Digest of the protocol profile the round
            runs under.
        capability_requirements_digest: Digest of the capability requirements
            a client must meet to enroll.
        update_policy: Trusted base-model digest and adapter parameter
            allowlist that every update is validated against.
        optimizer: Local optimizer settings.
        privacy: Privacy settings; a clipping norm is set exactly when
            ``update_policy`` requires clipped updates.
        cohort: Cohort policy; its quorum is at least the minimum group size.
        schedule: Round phase windows.
        expected_metrics: Aggregate metric identifiers the round releases.
        schema_version: Exact supported manifest schema identifier.

    Raises:
        FederatedRoundManifestError: If a field is malformed or the fields
            contradict each other.
    """

    federation_ref: str
    round_index: int
    previous_manifest_digest: str | None
    protocol_profile_digest: str
    capability_requirements_digest: str
    update_policy: FederatedUpdatePolicy
    optimizer: FederatedOptimizerSettings
    privacy: FederatedRoundPrivacy
    cohort: FederatedCohortPolicy
    schedule: FederatedRoundSchedule
    expected_metrics: tuple[str, ...] = ()
    schema_version: str = FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or self.schema_version != FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION
        ):
            _fail("unsupported_schema", "unsupported round manifest schema")
        for field in (
            "federation_ref",
            "protocol_profile_digest",
            "capability_requirements_digest",
        ):
            _require_digest(getattr(self, field))
        _integer(
            self.round_index, 0, MAX_FEDERATED_ROUND_INDEX, "invalid_round_binding"
        )
        if self.round_index == 0:
            if self.previous_manifest_digest is not None:
                _fail("invalid_round_binding", "first round has no previous manifest")
        else:
            if self.previous_manifest_digest is None:
                _fail("invalid_round_binding", "previous manifest digest is required")
            _require_digest(self.previous_manifest_digest)
        for field, kind, code in (
            ("update_policy", FederatedUpdatePolicy, "invalid_update_policy"),
            ("optimizer", FederatedOptimizerSettings, "invalid_optimizer"),
            ("privacy", FederatedRoundPrivacy, "invalid_privacy"),
            ("cohort", FederatedCohortPolicy, "invalid_cohort"),
            ("schedule", FederatedRoundSchedule, "invalid_schedule"),
        ):
            if type(getattr(self, field)) is not kind:
                _fail(code, f"invalid {field.replace('_', ' ')}")
        if (self.privacy.clipping_norm is not None) != (
            self.update_policy.require_clipped
        ):
            _fail("invalid_privacy", "clipping settings disagree")
        if self.cohort.minimum_participants < self.privacy.minimum_group_size:
            _fail("invalid_cohort", "quorum is below the minimum group size")
        metrics = self.expected_metrics
        if (
            type(metrics) is not tuple
            or len(metrics) > MAX_FEDERATED_EXPECTED_METRICS
            or any(
                type(item) is not str or not _METRIC_ID.fullmatch(item)
                for item in metrics
            )
            or len(set(metrics)) != len(metrics)
        ):
            _fail("invalid_metrics", "invalid expected metrics")
        object.__setattr__(self, "expected_metrics", tuple(sorted(metrics)))

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the manifest."""

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return "sha256:" + hashlib.sha256(_DOMAIN + canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical order."""

        policy = self.update_policy
        return {
            "schema_version": self.schema_version,
            "federation_ref": self.federation_ref,
            "round_index": self.round_index,
            "previous_manifest_digest": self.previous_manifest_digest,
            "protocol_profile_digest": self.protocol_profile_digest,
            "capability_requirements_digest": self.capability_requirements_digest,
            "update_policy": {
                "model_digest": policy.model_digest,
                "adapter_format": policy.adapter_format,
                "parameters": [item.to_dict() for item in policy.parameters],
                "require_clipped": policy.require_clipped,
                "max_total_elements": policy.max_total_elements,
            },
            "optimizer": self.optimizer.to_dict(),
            "privacy": self.privacy.to_dict(),
            "cohort": self.cohort.to_dict(),
            "schedule": self.schedule.to_dict(),
            "expected_metrics": list(self.expected_metrics),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedRoundManifest:
        """Validate a JSON-style mapping with exactly the manifest fields.

        Raises:
            FederatedRoundManifestError: On any missing, extra or malformed
                field at any nesting level.
        """

        payload = _require_fields(payload, _MANIFEST_FIELDS)
        policy = _require_fields(payload["update_policy"], _POLICY_FIELDS)
        optimizer = _require_fields(payload["optimizer"], _OPTIMIZER_FIELDS)
        privacy = _require_fields(payload["privacy"], _PRIVACY_FIELDS)
        cohort = _require_fields(payload["cohort"], _COHORT_FIELDS)
        metrics = payload["expected_metrics"]
        if type(metrics) is not list:
            _fail("invalid_metrics", "invalid expected metrics")
        return cls(
            schema_version=payload["schema_version"],
            federation_ref=payload["federation_ref"],
            round_index=payload["round_index"],
            previous_manifest_digest=payload["previous_manifest_digest"],
            protocol_profile_digest=payload["protocol_profile_digest"],
            capability_requirements_digest=payload["capability_requirements_digest"],
            update_policy=_parse_policy(policy),
            optimizer=FederatedOptimizerSettings(
                name=_parse_optimizer(optimizer.pop("name")), **optimizer
            ),
            privacy=FederatedRoundPrivacy(**privacy),
            cohort=FederatedCohortPolicy(
                minimum_participants=cohort["minimum_participants"],
                maximum_participants=cohort["maximum_participants"],
                minimum_example_count_band=_parse_band(
                    cohort["minimum_example_count_band"]
                ),
            ),
            schedule=_parse_schedule(payload["schedule"]),
            expected_metrics=tuple(metrics),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedRoundManifest:
        """Parse bounded JSON, rejecting duplicate keys and non-finite numbers.

        Raises:
            FederatedRoundManifestError: On invalid JSON or an invalid manifest.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid round manifest JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except FederatedRoundManifestError as error:
            raise FederatedRoundManifestError(error.code, str(error)) from None
        except (ValueError, RecursionError):
            raise FederatedRoundManifestError(
                "invalid_json", "invalid round manifest JSON"
            ) from None
        return cls.from_dict(decoded)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_round_manifest(
    payload: str,
    *,
    expected_digest: str,
    profile: FederatedProtocolProfile | None = None,
) -> FederatedRoundManifest:
    """Parse a manifest and require it to match a trusted digest reference.

    Args:
        payload: Manifest JSON received from an untrusted channel.
        expected_digest: Trusted ``sha256:`` reference, for example from a
            signed transfer record.
        profile: Optional verified protocol profile. When given, its digest
            must match the manifest and it must allow every mechanism the
            round's privacy settings use.

    Returns:
        The verified manifest.

    Raises:
        FederatedRoundManifestError: With ``invalid_digest``,
            ``digest_mismatch``, ``profile_mismatch``,
            ``profile_disallows_mechanism`` or a parsing code. No digest or
            value is included in the message.
    """

    _require_digest(expected_digest)
    manifest = FederatedRoundManifest.from_json(payload)
    if not hmac.compare_digest(manifest.digest, expected_digest):
        _fail("digest_mismatch", "round manifest digest does not match")
    if profile is not None:
        if type(profile) is not FederatedProtocolProfile:
            raise TypeError("profile must be FederatedProtocolProfile")
        if not hmac.compare_digest(profile.digest, manifest.protocol_profile_digest):
            _fail("profile_mismatch", "protocol profile does not match the manifest")
        if not all(profile.allows(item) for item in manifest.privacy.mechanisms):
            _fail("profile_disallows_mechanism", "profile does not allow a mechanism")
    return manifest


def check_round_executable(
    manifest: FederatedRoundManifest,
    *,
    lifecycle: FederatedRoundLifecycle,
    now: datetime,
) -> None:
    """Fail unless a client may run local training for this round now.

    Local training runs only while the round is ``collecting`` and the
    caller-supplied UTC time falls inside the update-submission window.

    Raises:
        FederatedRoundManifestError: With ``not_executable_state`` or
            ``outside_submission_window``.
        TypeError: If an argument has the wrong type.
    """

    if type(manifest) is not FederatedRoundManifest:
        raise TypeError("manifest must be FederatedRoundManifest")
    if type(lifecycle) is not FederatedRoundLifecycle:
        raise TypeError("lifecycle must be FederatedRoundLifecycle")
    if lifecycle.state is not FederatedRoundState.COLLECTING:
        _fail("not_executable_state", "round is not collecting updates")
    try:
        phase = manifest.schedule.active_phase_at(now)
    except FederatedScheduleError:
        _fail("outside_submission_window", "invalid execution time")
    if phase is not FederatedSchedulePhase.UPDATE_SUBMISSION:
        _fail("outside_submission_window", "outside the update submission window")


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedRoundManifestError(code, message)


def _require_digest(value: object) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail("invalid_digest", "invalid sha256 digest reference")


def _integer(value: object, minimum: int, maximum: int, code: str) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        _fail(code, "integer setting is out of range")


def _number(
    value: object, minimum: float, maximum: float, code: str, inclusive: bool
) -> float:
    if type(value) not in (int, float):
        _fail(code, "numeric setting is invalid")
    number = float(value)  # type: ignore[arg-type]
    low_ok = number >= minimum if inclusive else number > minimum
    if not math.isfinite(number) or not low_ok or number > maximum:
        _fail(code, "numeric setting is out of range")
    return number


def _parse_policy(policy: dict[str, Any]) -> FederatedUpdatePolicy:
    parameters = policy["parameters"]
    if type(parameters) is not list:
        _fail("invalid_update_policy", "invalid update policy")
    try:
        parsed = []
        for item in parameters:
            item = _require_fields(item, _PARAMETER_FIELDS)
            shape = item["shape"]
            if type(shape) is not list:
                _fail("invalid_update_policy", "invalid update policy")
            parsed.append(
                FederatedParameterMetadata(
                    name=item["name"], shape=tuple(shape), dtype=item["dtype"]
                )
            )
        return FederatedUpdatePolicy(
            model_digest=policy["model_digest"],
            parameters=tuple(parsed),
            adapter_format=policy["adapter_format"],
            require_clipped=policy["require_clipped"],
            max_total_elements=policy["max_total_elements"],
        )
    except FederatedUpdateMetadataError:
        _fail("invalid_update_policy", "invalid update policy")


def _parse_schedule(schedule: object) -> FederatedRoundSchedule:
    if type(schedule) is not dict:
        _fail("invalid_schedule", "invalid round schedule")
    try:
        return FederatedRoundSchedule.from_dict(schedule)
    except (ValueError, TypeError):
        _fail("invalid_schedule", "invalid round schedule")


def _parse_optimizer(value: object) -> FederatedOptimizer:
    known = {member.value: member for member in FederatedOptimizer}
    if type(value) is not str or value not in known:
        _fail("invalid_optimizer", "unknown optimizer")
    return known[value]


def _parse_band(value: object) -> FederatedExampleCountBand:
    known = {member.value: member for member in FederatedExampleCountBand}
    if type(value) is not str or value not in known:
        _fail("invalid_cohort", "unknown example count band")
    return known[value]


def _require_fields(payload: object, expected: frozenset[str]) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail("invalid_fields", "invalid round manifest fields")
    return dict(payload)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate round manifest fields")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    _fail("invalid_json", "non-finite round manifest number")


__all__ = [
    "FEDERATED_ROUND_MANIFEST_ERROR_CODES",
    "FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION",
    "MAX_FEDERATED_EXPECTED_METRICS",
    "MAX_FEDERATED_PARTICIPANTS",
    "MAX_FEDERATED_ROUND_INDEX",
    "FederatedCohortPolicy",
    "FederatedOptimizer",
    "FederatedOptimizerSettings",
    "FederatedRoundManifest",
    "FederatedRoundManifestError",
    "FederatedRoundPrivacy",
    "check_round_executable",
    "verify_round_manifest",
]
