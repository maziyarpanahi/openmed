"""Compile private-training data-use terms into fail-closed preflight checks.

A site that joins private training declares what its data may be used for:
which training stages, tasks and model families it permits, which derivative
artifacts may leave a round, how long anything may be retained, and which
consent or data-use tags (:class:`~openmed.compliance.data_use.DataUseTag`)
apply to the data. :func:`compile_training_use_policy` turns those declarative
terms into an immutable, canonical :class:`CompiledTrainingUsePolicy` that is
identified by a domain-separated SHA-256 digest. The compiled policy answers a
preflight question for each training, evaluation, retention, aggregation and
release step before any local execution starts.

Tag enforcement reuses :class:`~openmed.compliance.data_use.DataUsePolicy`:
each training stage maps to the data-use actions it implies, and the site's
tags are evaluated against those actions with the same denied-action map the
pipeline uses. A federation charter can narrow the permitted tasks further. This
module accepts any object that satisfies :class:`TrainingCharter`, such as the
charter a
:class:`~openmed.compliance.governance.federation_charter.CharterHistory`
reports as active for a round, or a :class:`CharterDigest` record, and binds
the compiled policy to its digest.

Decisions carry a trace of check codes, outcomes and reason codes plus the
policy, request and decision digests. They never copy source records, legal
text, task names or model names into the trace, and exceptions carry closed
codes and field names only, never caller values. Anything unknown, malformed,
outside the policy window or bound to a different charter is denied: the
module fails closed and performs no network call.

This is an engineering control, not a compliance certification or a legal
interpretation of the underlying agreement.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType, SimpleNamespace
from typing import Any, Final, Protocol, TypeVar, runtime_checkable

from openmed.compliance.data_use import (
    DEFAULT_DATA_USE_POLICY,
    DataUseAction,
    DataUsePolicy,
    DataUseTag,
    normalize_data_use_actions,
    normalize_data_use_tags,
)
from openmed.core.errors import LegacyRootedError
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

TRAINING_USE_TERMS_SCHEMA_VERSION: Final = (
    "openmed.compliance.governance.training_use_terms.v1"
)
COMPILED_TRAINING_USE_POLICY_SCHEMA_VERSION: Final = (
    "openmed.compliance.governance.training_use_policy.v1"
)
TRAINING_USE_DECISION_SCHEMA_VERSION: Final = (
    "openmed.compliance.governance.training_use_decision.v1"
)
MAX_TRAINING_USE_CODES: Final = 128
MAX_RETENTION_DAYS: Final = 36_500
MAX_POLICY_ROUND: Final = 1_000_000

_TERMS_DOMAIN: Final = b"openmed.compliance.governance.training_use_terms.v1\0"
_POLICY_DOMAIN: Final = b"openmed.compliance.governance.training_use_policy.v1\0"
_REQUEST_DOMAIN: Final = b"openmed.compliance.governance.training_use_request.v1\0"
_DECISION_DOMAIN: Final = b"openmed.compliance.governance.training_use_decision.v1\0"
_DATA_USE_DOMAIN: Final = b"openmed.compliance.data_use.policy.v1\0"
_CODE_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_DIGEST_RE: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")


class TrainingStage(str, Enum):
    """Private-training steps that a compiled policy gates."""

    TRAINING = "training"
    EVALUATION = "evaluation"
    RETENTION = "retention"
    AGGREGATION = "aggregation"
    RELEASE = "release"


class DerivativeArtifact(str, Enum):
    """Derivative artifacts a site may allow a round to keep or release."""

    ADAPTER = "adapter"
    AGGREGATE_UPDATE = "aggregate-update"
    CHECKPOINT = "checkpoint"
    DISTILLED_MODEL = "distilled-model"
    EMBEDDINGS = "embeddings"
    EVALUATION_METRICS = "evaluation-metrics"
    SYNTHETIC_DATA = "synthetic-data"


class TrainingUseCheck(str, Enum):
    """Preflight checks, listed in the order every decision trace records."""

    POLICY_WINDOW = "policy_window"
    CHARTER_BINDING = "charter_binding"
    STAGE_PERMITTED = "stage_permitted"
    DATA_USE_TAGS = "data_use_tags"
    TASK_PERMITTED = "task_permitted"
    MODEL_FAMILY_PERMITTED = "model_family_permitted"
    ARTIFACT_PERMITTED = "artifact_permitted"
    RETENTION_CEILING = "retention_ceiling"


class TrainingUseOutcome(str, Enum):
    """Outcome of one preflight check."""

    PASS = "pass"
    DENY = "deny"
    NOT_APPLICABLE = "not_applicable"


class TrainingUseReason(str, Enum):
    """Closed reason codes recorded in a decision trace."""

    ALLOWED = "allowed"
    NOT_APPLICABLE = "not_applicable"
    POLICY_NOT_YET_EFFECTIVE = "policy_not_yet_effective"
    POLICY_EXPIRED = "policy_expired"
    CHARTER_REQUIRED = "charter_required"
    CHARTER_MISMATCH = "charter_mismatch"
    CHARTER_NOT_BOUND = "charter_not_bound"
    STAGE_NOT_PERMITTED = "stage_not_permitted"
    DATA_USE_DENIED = "data_use_denied"
    TASK_NOT_PERMITTED = "task_not_permitted"
    TASK_NOT_CHARTERED = "task_not_chartered"
    MODEL_FAMILY_NOT_PERMITTED = "model_family_not_permitted"
    ARTIFACT_REQUIRED = "artifact_required"
    ARTIFACT_NOT_PERMITTED = "artifact_not_permitted"
    RETENTION_DAYS_REQUIRED = "retention_days_required"
    RETENTION_EXCEEDS_CEILING = "retention_exceeds_ceiling"


DEFAULT_STAGE_ACTIONS: Final[Mapping[TrainingStage, frozenset[DataUseAction]]] = (
    MappingProxyType(
        {
            TrainingStage.TRAINING: frozenset(
                {
                    DataUseAction.PROCESS,
                    DataUseAction.RESEARCH,
                    DataUseAction.SECONDARY_USE,
                }
            ),
            TrainingStage.EVALUATION: frozenset(
                {DataUseAction.PROCESS, DataUseAction.RESEARCH}
            ),
            TrainingStage.RETENTION: frozenset({DataUseAction.RETENTION}),
            TrainingStage.AGGREGATION: frozenset(
                {DataUseAction.PROCESS, DataUseAction.SECONDARY_USE}
            ),
            TrainingStage.RELEASE: frozenset(
                {DataUseAction.SECONDARY_USE, DataUseAction.EXPORT}
            ),
        }
    )
)
"""Data-use actions each training stage implies.

Training and aggregation use the data beyond the purpose it was collected for,
so they imply ``secondary-use``; releasing a derivative artifact beyond the
round also implies ``export``. Retention implies ``retention``.
"""

_TERMS_FIELDS: Final = frozenset(
    {
        "data_use_tags",
        "effective_round",
        "expires_round",
        "max_retention_days",
        "permitted_artifacts",
        "permitted_model_families",
        "permitted_stages",
        "permitted_tasks",
        "policy_id",
        "schema_version",
        "source_terms_digest",
        "version",
    }
)
_POLICY_FIELDS: Final = frozenset(
    {
        "blocked_stages",
        "charter_digest",
        "data_use_policy_digest",
        "data_use_tags",
        "digest",
        "effective_round",
        "expires_round",
        "max_retention_days",
        "permitted_artifacts",
        "permitted_model_families",
        "permitted_stages",
        "permitted_tasks",
        "policy_id",
        "schema_version",
        "source_terms_digest",
        "stage_actions",
        "terms_digest",
        "unchartered_tasks",
        "version",
    }
)


class TrainingUsePolicyError(ValueError, LegacyRootedError):
    """Raised when terms, a charter, a request or a stored policy is invalid.

    Attributes:
        code: Stable machine-readable error code.
        field: Name of the offending field, or ``None``.

    The message is built from the code and field name only and never repeats a
    submitted value.
    """

    def __init__(self, code: str, field: str | None = None) -> None:
        self.code = code
        self.field = field
        suffix = "" if field is None else f" ({field})"
        super().__init__(f"training-use policy refused: {code}{suffix}")


class TrainingUsePolicyViolation(PermissionError, LegacyRootedError):
    """Raised by :meth:`CompiledTrainingUsePolicy.enforce` on a denied request.

    Attributes:
        decision: The value-free denied decision.
    """

    def __init__(self, decision: TrainingUseDecision) -> None:
        self.decision = decision
        codes = ", ".join(decision.reason_codes)
        super().__init__(f"training-use policy denied {decision.stage.value}: {codes}")


@runtime_checkable
class TrainingCharter(Protocol):
    """Federation charter surface a compiled policy can bind to.

    :class:`~openmed.compliance.governance.federation_charter.FederationCharter`
    satisfies this protocol through its ``digest`` property and
    ``permitted_tasks`` field. A charter history has no single digest: bind
    each round to ``CharterHistory.active(round_index)`` and put that
    charter's digest on the round's requests. Only the digest and the
    permitted task codes are read; membership and governance details stay with
    the charter.
    """

    @property
    def digest(self) -> str:
        """Return the charter's ``sha256:`` digest."""

    @property
    def permitted_tasks(self) -> tuple[str, ...]:
        """Return the task codes the charter permits."""


@dataclass(frozen=True, slots=True)
class CharterDigest:
    """Typed charter digest and task list for callers without a charter object.

    Attributes:
        digest: ``sha256:`` digest of the charter.
        permitted_tasks: Task codes the charter permits.
    """

    digest: str
    permitted_tasks: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", _digest_value(self.digest, "digest"))
        object.__setattr__(
            self,
            "permitted_tasks",
            _codes(self.permitted_tasks, "permitted_tasks", allow_empty=False),
        )


@dataclass(frozen=True, slots=True)
class TrainingUseTerms:
    """Declarative data-use terms one site attaches to private training.

    Attributes:
        policy_id: Opaque policy code, for example ``site-terms.v3``. It must
            not encode a site, person or dataset name.
        version: Positive policy version.
        data_use_tags: Consent and data-use tags that apply to the site data.
        permitted_stages: Training stages the terms allow at all.
        permitted_tasks: Task codes the terms allow.
        permitted_model_families: Model-family codes the terms allow.
        permitted_artifacts: Derivative artifacts a round may keep or release.
        max_retention_days: Retention ceiling in days; ``0`` forbids retention.
        effective_round: First round sequence the terms apply to.
        expires_round: Last round sequence the terms apply to, or ``None``.
        source_terms_digest: Optional ``sha256:`` digest of the agreement text
            held by the site. The text itself is never accepted.
    """

    policy_id: str
    version: int
    data_use_tags: tuple[DataUseTag, ...]
    permitted_stages: tuple[TrainingStage, ...]
    permitted_tasks: tuple[str, ...]
    permitted_model_families: tuple[str, ...]
    permitted_artifacts: tuple[DerivativeArtifact, ...] = ()
    max_retention_days: int = 0
    effective_round: int = 0
    expires_round: int | None = None
    source_terms_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_id", _code(self.policy_id, "policy_id"))
        object.__setattr__(
            self,
            "version",
            _int(self.version, "version", minimum=1, maximum=MAX_POLICY_ROUND),
        )
        object.__setattr__(self, "data_use_tags", _data_use_tags(self.data_use_tags))
        object.__setattr__(
            self,
            "permitted_stages",
            _enum_values(self.permitted_stages, TrainingStage, "permitted_stages"),
        )
        object.__setattr__(
            self, "permitted_tasks", _codes(self.permitted_tasks, "permitted_tasks")
        )
        object.__setattr__(
            self,
            "permitted_model_families",
            _codes(self.permitted_model_families, "permitted_model_families"),
        )
        object.__setattr__(
            self,
            "permitted_artifacts",
            _enum_values(
                self.permitted_artifacts, DerivativeArtifact, "permitted_artifacts"
            ),
        )
        object.__setattr__(
            self,
            "max_retention_days",
            _int(
                self.max_retention_days,
                "max_retention_days",
                minimum=0,
                maximum=MAX_RETENTION_DAYS,
            ),
        )
        object.__setattr__(
            self,
            "effective_round",
            _int(
                self.effective_round,
                "effective_round",
                minimum=0,
                maximum=MAX_POLICY_ROUND,
            ),
        )
        if self.expires_round is not None:
            object.__setattr__(
                self,
                "expires_round",
                _int(
                    self.expires_round,
                    "expires_round",
                    minimum=0,
                    maximum=MAX_POLICY_ROUND,
                ),
            )
            if self.expires_round < self.effective_round:
                raise TrainingUsePolicyError("invalid_policy_window", "expires_round")
        if self.source_terms_digest is not None:
            object.__setattr__(
                self,
                "source_terms_digest",
                _digest_value(self.source_terms_digest, "source_terms_digest"),
            )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> TrainingUseTerms:
        """Parse terms from a closed JSON-style mapping.

        Args:
            payload: Mapping with ``schema_version`` set to
                :data:`TRAINING_USE_TERMS_SCHEMA_VERSION` and only the
                documented term fields.

        Returns:
            The validated terms.

        Raises:
            TrainingUsePolicyError: If the mapping has unknown or missing
                fields, the wrong schema version or an invalid value.
        """

        values = _closed_mapping(payload, _TERMS_FIELDS, "terms")
        if values.get("schema_version") != TRAINING_USE_TERMS_SCHEMA_VERSION:
            raise TrainingUsePolicyError("unsupported_schema_version", "schema_version")
        required = (
            "policy_id",
            "version",
            "data_use_tags",
            "permitted_stages",
            "permitted_tasks",
            "permitted_model_families",
        )
        for name in required:
            if name not in values:
                raise TrainingUsePolicyError("missing_field", name)
        return cls(
            policy_id=values["policy_id"],
            version=values["version"],
            data_use_tags=values["data_use_tags"],
            permitted_stages=values["permitted_stages"],
            permitted_tasks=values["permitted_tasks"],
            permitted_model_families=values["permitted_model_families"],
            permitted_artifacts=values.get("permitted_artifacts", ()),
            max_retention_days=values.get("max_retention_days", 0),
            effective_round=values.get("effective_round", 0),
            expires_round=values.get("expires_round"),
            source_terms_digest=values.get("source_terms_digest"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON-compatible terms mapping."""

        return {
            "schema_version": TRAINING_USE_TERMS_SCHEMA_VERSION,
            "policy_id": self.policy_id,
            "version": self.version,
            "data_use_tags": [tag.value for tag in self.data_use_tags],
            "permitted_stages": [stage.value for stage in self.permitted_stages],
            "permitted_tasks": list(self.permitted_tasks),
            "permitted_model_families": list(self.permitted_model_families),
            "permitted_artifacts": [item.value for item in self.permitted_artifacts],
            "max_retention_days": self.max_retention_days,
            "effective_round": self.effective_round,
            "expires_round": self.expires_round,
            "source_terms_digest": self.source_terms_digest,
        }

    @property
    def digest(self) -> str:
        """Return the domain-separated digest of the canonical terms."""

        return _digest(_TERMS_DOMAIN, self.to_dict())


@dataclass(frozen=True, slots=True)
class TrainingUseRequest:
    """One private-training step to check before local execution starts.

    Attributes:
        stage: Training stage the step belongs to.
        task: Task code the step serves.
        model_family: Model-family code the step trains or evaluates.
        round_index: Round sequence the step runs in.
        artifact: Derivative artifact the step keeps or releases, if any.
            Required for :attr:`TrainingStage.RELEASE`.
        retention_days: Days anything from the step is kept, if any. Required
            for :attr:`TrainingStage.RETENTION`.
        charter_digest: ``sha256:`` digest of the charter the round runs under.
    """

    stage: TrainingStage
    task: str
    model_family: str
    round_index: int
    artifact: DerivativeArtifact | None = None
    retention_days: int | None = None
    charter_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "stage",
            _enum_value(self.stage, TrainingStage, "stage", "invalid_request"),
        )
        object.__setattr__(self, "task", _code(self.task, "task", "invalid_request"))
        object.__setattr__(
            self,
            "model_family",
            _code(self.model_family, "model_family", "invalid_request"),
        )
        object.__setattr__(
            self,
            "round_index",
            _int(
                self.round_index,
                "round_index",
                minimum=0,
                maximum=MAX_POLICY_ROUND,
                code="invalid_request",
            ),
        )
        if self.artifact is not None:
            object.__setattr__(
                self,
                "artifact",
                _enum_value(
                    self.artifact, DerivativeArtifact, "artifact", "invalid_request"
                ),
            )
        if self.retention_days is not None:
            object.__setattr__(
                self,
                "retention_days",
                _int(
                    self.retention_days,
                    "retention_days",
                    minimum=0,
                    maximum=MAX_RETENTION_DAYS,
                    code="invalid_request",
                ),
            )
        if self.charter_digest is not None:
            object.__setattr__(
                self,
                "charter_digest",
                _digest_value(self.charter_digest, "charter_digest", "invalid_request"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical request mapping used for the request digest.

        The mapping holds the request's task and model codes; decisions only
        carry its digest.
        """

        return {
            "stage": self.stage.value,
            "task": self.task,
            "model_family": self.model_family,
            "round_index": self.round_index,
            "artifact": None if self.artifact is None else self.artifact.value,
            "retention_days": self.retention_days,
            "charter_digest": self.charter_digest,
        }

    @property
    def digest(self) -> str:
        """Return the domain-separated digest of the canonical request."""

        return _digest(_REQUEST_DOMAIN, self.to_dict())


@dataclass(frozen=True, slots=True)
class TrainingUseTraceStep:
    """One value-free step of a decision trace.

    Attributes:
        check: The preflight check.
        outcome: Whether the check passed, denied or did not apply.
        reason_code: Closed reason code for the outcome.
        data_use_denials: ``tag:action`` code pairs, set only when the
            data-use tags denied the stage.
    """

    check: TrainingUseCheck
    outcome: TrainingUseOutcome
    reason_code: TrainingUseReason
    data_use_denials: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible trace step."""

        payload: dict[str, Any] = {
            "check": self.check.value,
            "outcome": self.outcome.value,
            "reason_code": self.reason_code.value,
        }
        if self.data_use_denials:
            payload["data_use_denials"] = list(self.data_use_denials)
        return payload


@dataclass(frozen=True, slots=True)
class TrainingUseDecision:
    """Value-free preflight decision for one request.

    Attributes:
        policy_id: Opaque code of the policy that decided.
        policy_digest: Digest of the compiled policy.
        request_digest: Digest of the canonical request.
        stage: Training stage that was checked.
        trace: One step per :class:`TrainingUseCheck`, in declaration order.
    """

    policy_id: str
    policy_digest: str
    request_digest: str
    stage: TrainingStage
    trace: tuple[TrainingUseTraceStep, ...]

    @property
    def allowed(self) -> bool:
        """Return whether no check denied the request."""

        return all(step.outcome is not TrainingUseOutcome.DENY for step in self.trace)

    @property
    def decision(self) -> str:
        """Return ``allow`` or ``deny``."""

        return "allow" if self.allowed else "deny"

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """Return the denial reason codes in trace order, or ``("allowed",)``."""

        denied = tuple(
            step.reason_code.value
            for step in self.trace
            if step.outcome is TrainingUseOutcome.DENY
        )
        return denied or (TrainingUseReason.ALLOWED.value,)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": TRAINING_USE_DECISION_SCHEMA_VERSION,
            "policy_id": self.policy_id,
            "policy_digest": self.policy_digest,
            "request_digest": self.request_digest,
            "stage": self.stage.value,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "trace": [step.to_dict() for step in self.trace],
        }

    @property
    def digest(self) -> str:
        """Return the domain-separated digest of the decision payload."""

        return _digest(_DECISION_DOMAIN, self._payload())

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible decision with its digest."""

        payload = self._payload()
        payload["digest"] = self.digest
        return payload

    def to_json(self) -> str:
        """Return the canonical compact JSON decision."""

        return _canonical_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class CompiledTrainingUsePolicy:
    """Immutable, digest-identified preflight policy compiled from terms.

    Build instances with :func:`compile_training_use_policy` or
    :meth:`from_dict`; both validate the content and recompute the digest.

    Attributes:
        policy_id: Opaque policy code.
        version: Policy version.
        terms_digest: Digest of the canonical source terms.
        charter_digest: Digest of the bound charter, or ``None``.
        data_use_policy_digest: Digest of the data-use denied-action map.
        data_use_tags: Tags that apply to the site data.
        stage_actions: Data-use actions each stage implies.
        permitted_stages: Stages the terms permit.
        blocked_stages: Stages the data-use tags deny, with ``tag:action``
            denial codes.
        permitted_tasks: Task codes permitted by the terms and the charter.
        unchartered_tasks: Task codes the terms permit but the charter does
            not.
        permitted_model_families: Model-family codes permitted.
        permitted_artifacts: Derivative artifacts permitted.
        max_retention_days: Retention ceiling in days.
        effective_round: First round sequence the policy applies to.
        expires_round: Last round sequence the policy applies to, or ``None``.
        source_terms_digest: Digest of the agreement text, or ``None``.
        digest: Domain-separated digest of every field above.
    """

    policy_id: str
    version: int
    terms_digest: str
    charter_digest: str | None
    data_use_policy_digest: str
    data_use_tags: tuple[DataUseTag, ...]
    stage_actions: Mapping[TrainingStage, tuple[DataUseAction, ...]]
    permitted_stages: tuple[TrainingStage, ...]
    blocked_stages: Mapping[TrainingStage, tuple[str, ...]]
    permitted_tasks: tuple[str, ...]
    unchartered_tasks: tuple[str, ...]
    permitted_model_families: tuple[str, ...]
    permitted_artifacts: tuple[DerivativeArtifact, ...]
    max_retention_days: int
    effective_round: int
    expires_round: int | None
    source_terms_digest: str | None
    digest: str

    def __post_init__(self) -> None:
        if _digest(_POLICY_DOMAIN, self._payload()) != self.digest:
            raise TrainingUsePolicyError("policy_digest_mismatch", "digest")

    def _payload(self) -> dict[str, Any]:
        return _policy_payload(self)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON-compatible policy with its digest."""

        payload = self._payload()
        payload["digest"] = self.digest
        return payload

    def to_json(self) -> str:
        """Return the canonical compact JSON policy."""

        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], *, expected_digest: str | None = None
    ) -> CompiledTrainingUsePolicy:
        """Load a stored compiled policy and verify its digest.

        The stored digest is not keyed: it catches accidental drift, but
        anyone who edits a stored policy can recompute it. Pass
        ``expected_digest`` from a trusted record whenever the mapping comes
        from storage that someone else can write.

        Args:
            payload: Mapping produced by :meth:`to_dict`.
            expected_digest: Optional ``sha256:`` digest of the policy taken
                from a trusted record; the loaded policy must match it.

        Returns:
            The verified compiled policy.

        Raises:
            TrainingUsePolicyError: If the mapping is malformed, uses an
                unknown code, does not match its stored digest, or does not
                match ``expected_digest`` (``policy_digest_mismatch``).
        """

        if expected_digest is not None:
            expected_digest = _digest_value(expected_digest, "expected_digest")
        values = _closed_mapping(payload, _POLICY_FIELDS, "policy")
        if set(values) != _POLICY_FIELDS:
            raise TrainingUsePolicyError("missing_field", "policy")
        if values["schema_version"] != COMPILED_TRAINING_USE_POLICY_SCHEMA_VERSION:
            raise TrainingUsePolicyError("unsupported_schema_version", "schema_version")
        stage_actions = _stage_mapping(
            values["stage_actions"], "stage_actions", _data_use_actions
        )
        blocked_stages = _stage_mapping(
            values["blocked_stages"],
            "blocked_stages",
            lambda items: _denial_codes(items),
        )
        policy = cls(
            policy_id=_code(values["policy_id"], "policy_id"),
            version=_int(
                values["version"], "version", minimum=1, maximum=MAX_POLICY_ROUND
            ),
            terms_digest=_digest_value(values["terms_digest"], "terms_digest"),
            charter_digest=_optional_digest(values["charter_digest"], "charter_digest"),
            data_use_policy_digest=_digest_value(
                values["data_use_policy_digest"], "data_use_policy_digest"
            ),
            data_use_tags=_data_use_tags(values["data_use_tags"]),
            stage_actions=MappingProxyType(stage_actions),
            permitted_stages=_enum_values(
                values["permitted_stages"], TrainingStage, "permitted_stages"
            ),
            blocked_stages=MappingProxyType(blocked_stages),
            permitted_tasks=_codes(values["permitted_tasks"], "permitted_tasks"),
            unchartered_tasks=_codes(values["unchartered_tasks"], "unchartered_tasks"),
            permitted_model_families=_codes(
                values["permitted_model_families"], "permitted_model_families"
            ),
            permitted_artifacts=_enum_values(
                values["permitted_artifacts"], DerivativeArtifact, "permitted_artifacts"
            ),
            max_retention_days=_int(
                values["max_retention_days"],
                "max_retention_days",
                minimum=0,
                maximum=MAX_RETENTION_DAYS,
            ),
            effective_round=_int(
                values["effective_round"],
                "effective_round",
                minimum=0,
                maximum=MAX_POLICY_ROUND,
            ),
            expires_round=(
                None
                if values["expires_round"] is None
                else _int(
                    values["expires_round"],
                    "expires_round",
                    minimum=0,
                    maximum=MAX_POLICY_ROUND,
                )
            ),
            source_terms_digest=_optional_digest(
                values["source_terms_digest"], "source_terms_digest"
            ),
            digest=_digest_value(values["digest"], "digest"),
        )
        if set(policy.stage_actions) != set(TrainingStage):
            raise TrainingUsePolicyError("invalid_policy", "stage_actions")
        if not set(policy.blocked_stages) <= set(TrainingStage):
            raise TrainingUsePolicyError("invalid_policy", "blocked_stages")
        if expected_digest is not None and not hmac.compare_digest(
            policy.digest, expected_digest
        ):
            raise TrainingUsePolicyError("policy_digest_mismatch", "expected_digest")
        return policy

    def preflight(self, request: TrainingUseRequest) -> TrainingUseDecision:
        """Check one request against every rule and return a full trace.

        Every check runs, so the trace shows each denial rather than only the
        first one.

        Args:
            request: The training step to check.

        Returns:
            A value-free decision; :attr:`TrainingUseDecision.allowed` is
            ``True`` only when no check denied the request.

        Raises:
            TrainingUsePolicyError: If ``request`` is not a
                :class:`TrainingUseRequest`.
        """

        if not isinstance(request, TrainingUseRequest):
            raise TrainingUsePolicyError("invalid_request", "request")
        trace = (
            self._check_window(request),
            self._check_charter(request),
            self._check_stage(request),
            self._check_data_use(request),
            self._check_task(request),
            self._check_model_family(request),
            self._check_artifact(request),
            self._check_retention(request),
        )
        return TrainingUseDecision(
            policy_id=self.policy_id,
            policy_digest=self.digest,
            request_digest=request.digest,
            stage=request.stage,
            trace=trace,
        )

    def enforce(self, request: TrainingUseRequest) -> TrainingUseDecision:
        """Return an allowed decision or raise a value-free violation.

        Raises:
            TrainingUsePolicyViolation: If any check denies the request.
        """

        decision = self.preflight(request)
        if not decision.allowed:
            raise TrainingUsePolicyViolation(decision)
        return decision

    def _check_window(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.POLICY_WINDOW
        if request.round_index < self.effective_round:
            return _deny(check, TrainingUseReason.POLICY_NOT_YET_EFFECTIVE)
        if self.expires_round is not None and request.round_index > self.expires_round:
            return _deny(check, TrainingUseReason.POLICY_EXPIRED)
        return _pass(check)

    def _check_charter(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.CHARTER_BINDING
        if self.charter_digest is None:
            if request.charter_digest is not None:
                return _deny(check, TrainingUseReason.CHARTER_NOT_BOUND)
            return _not_applicable(check)
        if request.charter_digest is None:
            return _deny(check, TrainingUseReason.CHARTER_REQUIRED)
        if request.charter_digest != self.charter_digest:
            return _deny(check, TrainingUseReason.CHARTER_MISMATCH)
        return _pass(check)

    def _check_stage(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.STAGE_PERMITTED
        if request.stage not in self.permitted_stages:
            return _deny(check, TrainingUseReason.STAGE_NOT_PERMITTED)
        return _pass(check)

    def _check_data_use(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.DATA_USE_TAGS
        denials = self.blocked_stages.get(request.stage, ())
        if denials:
            return TrainingUseTraceStep(
                check,
                TrainingUseOutcome.DENY,
                TrainingUseReason.DATA_USE_DENIED,
                denials,
            )
        return _pass(check)

    def _check_task(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.TASK_PERMITTED
        if request.task in self.permitted_tasks:
            return _pass(check)
        if request.task in self.unchartered_tasks:
            return _deny(check, TrainingUseReason.TASK_NOT_CHARTERED)
        return _deny(check, TrainingUseReason.TASK_NOT_PERMITTED)

    def _check_model_family(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.MODEL_FAMILY_PERMITTED
        if request.model_family not in self.permitted_model_families:
            return _deny(check, TrainingUseReason.MODEL_FAMILY_NOT_PERMITTED)
        return _pass(check)

    def _check_artifact(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.ARTIFACT_PERMITTED
        if request.artifact is None:
            if request.stage is TrainingStage.RELEASE:
                return _deny(check, TrainingUseReason.ARTIFACT_REQUIRED)
            return _not_applicable(check)
        if request.artifact not in self.permitted_artifacts:
            return _deny(check, TrainingUseReason.ARTIFACT_NOT_PERMITTED)
        return _pass(check)

    def _check_retention(self, request: TrainingUseRequest) -> TrainingUseTraceStep:
        check = TrainingUseCheck.RETENTION_CEILING
        if request.retention_days is None:
            if request.stage is TrainingStage.RETENTION:
                return _deny(check, TrainingUseReason.RETENTION_DAYS_REQUIRED)
            return _not_applicable(check)
        if request.retention_days > self.max_retention_days:
            return _deny(check, TrainingUseReason.RETENTION_EXCEEDS_CEILING)
        return _pass(check)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def compile_training_use_policy(
    terms: TrainingUseTerms | Mapping[str, Any],
    *,
    charter: TrainingCharter | None = None,
    data_use_policy: DataUsePolicy = DEFAULT_DATA_USE_POLICY,
    stage_actions: Mapping[TrainingStage | str, Iterable[DataUseAction | str]]
    | None = None,
) -> CompiledTrainingUsePolicy:
    """Compile declarative terms into a canonical preflight policy.

    Compilation is deterministic: the same terms, charter and data-use policy
    always produce the same policy and digest, whatever order the input lists
    use.

    Args:
        terms: The site's terms, or a mapping accepted by
            :meth:`TrainingUseTerms.from_mapping`.
        charter: Optional federation charter. When given, tasks outside the
            charter are denied and every request must name this charter's
            digest.
        data_use_policy: Denied-action map used to evaluate the site's tags.
        stage_actions: Optional replacement for :data:`DEFAULT_STAGE_ACTIONS`.
            It must cover every stage with at least one action.

    Returns:
        The compiled, digest-identified policy.

    Raises:
        TrainingUsePolicyError: If any input is invalid.
    """

    if isinstance(terms, Mapping):
        terms = TrainingUseTerms.from_mapping(terms)
    if not isinstance(terms, TrainingUseTerms):
        raise TrainingUsePolicyError("invalid_terms", "terms")
    if not isinstance(data_use_policy, DataUsePolicy):
        raise TrainingUsePolicyError("invalid_data_use_policy", "data_use_policy")
    resolved_actions = _resolve_stage_actions(
        DEFAULT_STAGE_ACTIONS if stage_actions is None else stage_actions
    )

    charter_digest: str | None = None
    permitted_tasks = terms.permitted_tasks
    unchartered_tasks: tuple[str, ...] = ()
    if charter is not None:
        charter_digest, charter_tasks = _read_charter(charter)
        permitted_tasks = tuple(t for t in terms.permitted_tasks if t in charter_tasks)
        unchartered_tasks = tuple(
            t for t in terms.permitted_tasks if t not in charter_tasks
        )

    blocked: dict[TrainingStage, tuple[str, ...]] = {}
    for stage, actions in resolved_actions.items():
        evaluation = data_use_policy.evaluate(terms.data_use_tags, actions)
        if not evaluation.allowed:
            blocked[stage] = tuple(
                sorted(
                    f"{item.tag.value}:{item.attempted_action.value}"
                    for item in evaluation.violations
                )
            )

    fields: dict[str, Any] = {
        "policy_id": terms.policy_id,
        "version": terms.version,
        "terms_digest": terms.digest,
        "charter_digest": charter_digest,
        "data_use_policy_digest": _data_use_policy_digest(data_use_policy),
        "data_use_tags": terms.data_use_tags,
        "stage_actions": MappingProxyType(dict(resolved_actions)),
        "permitted_stages": terms.permitted_stages,
        "blocked_stages": MappingProxyType(blocked),
        "permitted_tasks": permitted_tasks,
        "unchartered_tasks": unchartered_tasks,
        "permitted_model_families": terms.permitted_model_families,
        "permitted_artifacts": terms.permitted_artifacts,
        "max_retention_days": terms.max_retention_days,
        "effective_round": terms.effective_round,
        "expires_round": terms.expires_round,
        "source_terms_digest": terms.source_terms_digest,
    }
    digest = _digest(_POLICY_DOMAIN, _policy_payload(SimpleNamespace(**fields)))
    return CompiledTrainingUsePolicy(**fields, digest=digest)


def _policy_payload(policy: Any) -> dict[str, Any]:
    return {
        "schema_version": COMPILED_TRAINING_USE_POLICY_SCHEMA_VERSION,
        "policy_id": policy.policy_id,
        "version": policy.version,
        "terms_digest": policy.terms_digest,
        "charter_digest": policy.charter_digest,
        "data_use_policy_digest": policy.data_use_policy_digest,
        "data_use_tags": [tag.value for tag in policy.data_use_tags],
        "stage_actions": {
            stage.value: [action.value for action in actions]
            for stage, actions in policy.stage_actions.items()
        },
        "permitted_stages": [stage.value for stage in policy.permitted_stages],
        "blocked_stages": {
            stage.value: list(denials)
            for stage, denials in policy.blocked_stages.items()
        },
        "permitted_tasks": list(policy.permitted_tasks),
        "unchartered_tasks": list(policy.unchartered_tasks),
        "permitted_model_families": list(policy.permitted_model_families),
        "permitted_artifacts": [item.value for item in policy.permitted_artifacts],
        "max_retention_days": policy.max_retention_days,
        "effective_round": policy.effective_round,
        "expires_round": policy.expires_round,
        "source_terms_digest": policy.source_terms_digest,
    }


def _read_charter(charter: Any) -> tuple[str, tuple[str, ...]]:
    try:
        digest = charter.digest
        tasks = charter.permitted_tasks
    except Exception:  # noqa: BLE001 - charters are caller-supplied protocols.
        raise TrainingUsePolicyError("invalid_charter", "charter") from None
    try:
        return (
            _digest_value(digest, "charter.digest", "invalid_charter"),
            _codes(tasks, "charter.permitted_tasks", code="invalid_charter"),
        )
    except TrainingUsePolicyError as exc:
        raise TrainingUsePolicyError("invalid_charter", exc.field) from None


def _resolve_stage_actions(
    value: Mapping[Any, Iterable[Any]],
) -> dict[TrainingStage, tuple[DataUseAction, ...]]:
    if not isinstance(value, Mapping):
        raise TrainingUsePolicyError("invalid_stage_actions", "stage_actions")
    resolved: dict[TrainingStage, tuple[DataUseAction, ...]] = {}
    for raw_stage, raw_actions in value.items():
        stage = _enum_value(raw_stage, TrainingStage, "stage_actions")
        if stage in resolved:
            raise TrainingUsePolicyError("duplicate_value", "stage_actions")
        actions = _data_use_actions(raw_actions)
        if not actions:
            raise TrainingUsePolicyError("invalid_stage_actions", "stage_actions")
        resolved[stage] = actions
    if set(resolved) != set(TrainingStage):
        raise TrainingUsePolicyError("invalid_stage_actions", "stage_actions")
    return {stage: resolved[stage] for stage in TrainingStage}


def _data_use_policy_digest(policy: DataUsePolicy) -> str:
    denied = {
        tag.value: sorted(action.value for action in actions)
        for tag, actions in policy.denied_actions.items()
    }
    return _digest(_DATA_USE_DOMAIN, denied)


def _pass(check: TrainingUseCheck) -> TrainingUseTraceStep:
    return TrainingUseTraceStep(
        check, TrainingUseOutcome.PASS, TrainingUseReason.ALLOWED
    )


def _deny(check: TrainingUseCheck, reason: TrainingUseReason) -> TrainingUseTraceStep:
    return TrainingUseTraceStep(check, TrainingUseOutcome.DENY, reason)


def _not_applicable(check: TrainingUseCheck) -> TrainingUseTraceStep:
    return TrainingUseTraceStep(
        check, TrainingUseOutcome.NOT_APPLICABLE, TrainingUseReason.NOT_APPLICABLE
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _digest(domain: bytes, value: Any) -> str:
    encoded = _canonical_json(value).encode("utf-8")
    return "sha256:" + hashlib.sha256(domain + encoded).hexdigest()


def _closed_mapping(
    payload: Any, allowed: frozenset[str], field: str
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TrainingUsePolicyError("invalid_mapping", field)
    try:
        items = list(payload.items())
    except Exception:  # noqa: BLE001 - mappings are caller-controlled protocols.
        raise TrainingUsePolicyError("invalid_mapping", field) from None
    values: dict[str, Any] = {}
    for key, value in items:
        if type(key) is not str or key not in allowed:
            raise TrainingUsePolicyError("unsupported_field", field)
        values[key] = value
    return values


def _sequence(value: Any, field: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise TrainingUsePolicyError("invalid_collection", field)
    try:
        items = tuple(value)
    except TypeError:
        raise TrainingUsePolicyError("invalid_collection", field) from None
    if len(items) > MAX_TRAINING_USE_CODES:
        raise TrainingUsePolicyError("collection_too_large", field)
    return items


def _code(value: Any, field: str, code: str = "invalid_code") -> str:
    if type(value) is not str or _CODE_RE.fullmatch(value) is None:
        raise TrainingUsePolicyError(code, field)
    return value


def _codes(
    value: Any,
    field: str,
    *,
    code: str = "invalid_code",
    allow_empty: bool = True,
) -> tuple[str, ...]:
    items = _sequence(value, field)
    codes = [_code(item, field, code) for item in items]
    if len(set(codes)) != len(codes):
        raise TrainingUsePolicyError("duplicate_value", field)
    if not codes and not allow_empty:
        raise TrainingUsePolicyError("empty_collection", field)
    return tuple(sorted(codes))


_EnumT = TypeVar("_EnumT", bound=Enum)


def _enum_value(
    value: Any, enum_type: type[_EnumT], field: str, code: str = "unknown_value"
) -> _EnumT:
    if isinstance(value, enum_type):
        return value
    if type(value) is not str:
        raise TrainingUsePolicyError(code, field)
    try:
        return enum_type(value)
    except ValueError:
        raise TrainingUsePolicyError(code, field) from None


def _enum_values(value: Any, enum_type: type[_EnumT], field: str) -> tuple[_EnumT, ...]:
    items = [_enum_value(item, enum_type, field) for item in _sequence(value, field)]
    if len(set(items)) != len(items):
        raise TrainingUsePolicyError("duplicate_value", field)
    return tuple(sorted(items, key=lambda item: item.value))


def _data_use_tags(value: Any) -> tuple[DataUseTag, ...]:
    items = _sequence(value, "data_use_tags")
    if any(not isinstance(item, (str, DataUseTag)) for item in items):
        raise TrainingUsePolicyError("unknown_value", "data_use_tags")
    try:
        return normalize_data_use_tags(items)
    except ValueError:
        # The shared normalizer names the rejected value; keep errors value-free.
        raise TrainingUsePolicyError("unknown_value", "data_use_tags") from None


def _data_use_actions(value: Any) -> tuple[DataUseAction, ...]:
    items = _sequence(value, "stage_actions")
    if any(not isinstance(item, (str, DataUseAction)) for item in items):
        raise TrainingUsePolicyError("unknown_value", "stage_actions")
    try:
        return normalize_data_use_actions(items)
    except ValueError:
        raise TrainingUsePolicyError("unknown_value", "stage_actions") from None


def _int(
    value: Any,
    field: str,
    *,
    minimum: int,
    maximum: int,
    code: str = "invalid_integer",
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise TrainingUsePolicyError(code, field)
    return value


def _digest_value(value: Any, field: str, code: str = "invalid_digest") -> str:
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise TrainingUsePolicyError(code, field)
    return value


def _optional_digest(value: Any, field: str) -> str | None:
    return None if value is None else _digest_value(value, field)


def _stage_mapping(value: Any, field: str, convert: Any) -> dict[TrainingStage, Any]:
    if not isinstance(value, Mapping):
        raise TrainingUsePolicyError("invalid_mapping", field)
    resolved: dict[TrainingStage, Any] = {}
    for raw_stage, items in value.items():
        stage = _enum_value(raw_stage, TrainingStage, field)
        resolved[stage] = convert(items)
    return {stage: resolved[stage] for stage in TrainingStage if stage in resolved}


def _denial_codes(value: Any) -> tuple[str, ...]:
    denials: list[str] = []
    for item in _sequence(value, "blocked_stages"):
        if type(item) is not str or item.count(":") != 1:
            raise TrainingUsePolicyError("invalid_policy", "blocked_stages")
        tag, action = item.split(":")
        _enum_value(tag, DataUseTag, "blocked_stages")
        _enum_value(action, DataUseAction, "blocked_stages")
        denials.append(item)
    if not denials or len(set(denials)) != len(denials):
        raise TrainingUsePolicyError("invalid_policy", "blocked_stages")
    return tuple(sorted(denials))


__all__ = [
    "COMPILED_TRAINING_USE_POLICY_SCHEMA_VERSION",
    "DEFAULT_STAGE_ACTIONS",
    "MAX_RETENTION_DAYS",
    "MAX_TRAINING_USE_CODES",
    "TRAINING_USE_DECISION_SCHEMA_VERSION",
    "TRAINING_USE_TERMS_SCHEMA_VERSION",
    "CharterDigest",
    "CompiledTrainingUsePolicy",
    "DerivativeArtifact",
    "TrainingCharter",
    "TrainingStage",
    "TrainingUseCheck",
    "TrainingUseDecision",
    "TrainingUseOutcome",
    "TrainingUsePolicyError",
    "TrainingUsePolicyViolation",
    "TrainingUseReason",
    "TrainingUseRequest",
    "TrainingUseTerms",
    "TrainingUseTraceStep",
    "compile_training_use_policy",
]
