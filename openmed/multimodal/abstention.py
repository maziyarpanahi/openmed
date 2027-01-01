"""Stable, metadata-only abstention records for multimodal pipelines.

The boundary in this module deliberately accepts only a stage and a reason
code.  It has no free-text field, so callers cannot accidentally serialize OCR
text, transcripts, DICOM values, file paths, URLs, or model prompts while
explaining why processing stopped.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

from openmed.core.errors import LegacyRootedError

__all__ = [
    "ABSTENTION_LATEST_SCHEMA_VERSION",
    "ABSTENTION_SCHEMA_VERSION",
    "GENERATIVE_ABSTENTION_REASONS",
    "AbstentionReason",
    "AbstentionRecord",
    "AbstentionStage",
    "AbstentionValidationError",
]


ABSTENTION_SCHEMA_VERSION: Final = 1
"""Wire version of the legacy media, quality and provider codes."""

ABSTENTION_LATEST_SCHEMA_VERSION: Final = 3
"""Newest wire version this module reads and writes."""

_NEWER_THAN_READER: Final = "schema_version is newer than reader supports"


class AbstentionValidationError(ValueError, LegacyRootedError):
    """Raised when an abstention record fails strict, PHI-safe validation."""


class AbstentionStage(str, Enum):
    """Pipeline stage at which multimodal processing stopped."""

    PREFLIGHT = "preflight"
    DECODE = "decode"
    INFERENCE = "inference"
    POST_PROCESS = "post_process"


class AbstentionReason(str, Enum):
    """Stable reason why a multimodal pipeline declined to continue."""

    UNSUPPORTED_MEDIA = "unsupported_media"
    MALFORMED_MEDIA = "malformed_media"
    RESOURCE_LIMIT = "resource_limit"
    LOW_QUALITY = "low_quality"
    PHI_UNCERTAINTY = "phi_uncertainty"
    SPEAKER_UNCERTAINTY = "speaker_uncertainty"
    TEMPORAL_INSTABILITY = "temporal_instability"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    CONSENT_UNAVAILABLE = "consent_unavailable"
    CONSENT_WITHDRAWN = "consent_withdrawn"
    CAPTURE_INTERRUPTED = "capture_interrupted"
    LANGUAGE_UNSUPPORTED = "language_unsupported"
    LANGUAGE_UNCERTAIN = "language_uncertain"
    POLICY_REFUSED = "policy_refused"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    SCHEMA_INCOMPLETE = "schema_incomplete"
    SCHEMA_VIOLATION = "schema_violation"
    CONTEXT_EXCEEDED = "context_exceeded"
    PROVIDER_UNQUALIFIED = "provider_unqualified"

    @property
    def schema_version(self) -> int:
        """Return the wire version required by this controlled code."""
        if self in GENERATIVE_ABSTENTION_REASONS:
            return 3
        return 2 if self in _V2_REASONS else ABSTENTION_SCHEMA_VERSION


_V2_REASONS: Final = frozenset(
    {
        AbstentionReason.CONSENT_UNAVAILABLE,
        AbstentionReason.CONSENT_WITHDRAWN,
        AbstentionReason.CAPTURE_INTERRUPTED,
        AbstentionReason.LANGUAGE_UNSUPPORTED,
        AbstentionReason.LANGUAGE_UNCERTAIN,
        AbstentionReason.POLICY_REFUSED,
    }
)

GENERATIVE_ABSTENTION_REASONS: Final = frozenset(
    {
        AbstentionReason.INSUFFICIENT_EVIDENCE,
        AbstentionReason.UNSUPPORTED_CLAIM,
        AbstentionReason.SCHEMA_INCOMPLETE,
        AbstentionReason.SCHEMA_VIOLATION,
        AbstentionReason.CONTEXT_EXCEEDED,
        AbstentionReason.PROVIDER_UNQUALIFIED,
    }
)
"""Schema-version-3 codes for generated output, valid at inference and post-process.

``insufficient_evidence``: no generated claim is bound to source evidence.
``unsupported_claim``: a generated claim cites nothing or cites outside the source.
``schema_incomplete``: generation stopped inside a constrained structure.
``schema_violation``: generated output failed strict schema validation.
``context_exceeded``: the input does not fit the model's context window.
``provider_unqualified``: no matching qualification evidence covers the provider.
"""


_ALLOWED_REASONS: Final = {
    AbstentionStage.PREFLIGHT: frozenset(
        {
            AbstentionReason.UNSUPPORTED_MEDIA,
            AbstentionReason.CONSENT_UNAVAILABLE,
            AbstentionReason.CONSENT_WITHDRAWN,
            AbstentionReason.LANGUAGE_UNSUPPORTED,
            AbstentionReason.POLICY_REFUSED,
            AbstentionReason.RESOURCE_LIMIT,
            AbstentionReason.PROVIDER_UNAVAILABLE,
        }
    ),
    AbstentionStage.DECODE: frozenset(
        {
            AbstentionReason.MALFORMED_MEDIA,
            AbstentionReason.CONSENT_WITHDRAWN,
            AbstentionReason.CAPTURE_INTERRUPTED,
            AbstentionReason.RESOURCE_LIMIT,
            AbstentionReason.LOW_QUALITY,
        }
    ),
    AbstentionStage.INFERENCE: frozenset(
        {
            AbstentionReason.RESOURCE_LIMIT,
            AbstentionReason.LOW_QUALITY,
            AbstentionReason.PHI_UNCERTAINTY,
            AbstentionReason.CONSENT_WITHDRAWN,
            AbstentionReason.CAPTURE_INTERRUPTED,
            AbstentionReason.LANGUAGE_UNSUPPORTED,
            AbstentionReason.LANGUAGE_UNCERTAIN,
            AbstentionReason.POLICY_REFUSED,
            AbstentionReason.SPEAKER_UNCERTAINTY,
            AbstentionReason.TEMPORAL_INSTABILITY,
            AbstentionReason.PROVIDER_UNAVAILABLE,
        }
        | GENERATIVE_ABSTENTION_REASONS
    ),
    AbstentionStage.POST_PROCESS: frozenset(
        {
            AbstentionReason.RESOURCE_LIMIT,
            AbstentionReason.LOW_QUALITY,
            AbstentionReason.PHI_UNCERTAINTY,
            AbstentionReason.CONSENT_WITHDRAWN,
            AbstentionReason.CAPTURE_INTERRUPTED,
            AbstentionReason.LANGUAGE_UNSUPPORTED,
            AbstentionReason.LANGUAGE_UNCERTAIN,
            AbstentionReason.POLICY_REFUSED,
            AbstentionReason.SPEAKER_UNCERTAINTY,
            AbstentionReason.TEMPORAL_INSTABILITY,
        }
        | GENERATIVE_ABSTENTION_REASONS
    ),
}

_REQUIRED_FIELDS: Final = frozenset({"schema_version", "stage", "reason"})


def _stage(value: object) -> AbstentionStage:
    try:
        return AbstentionStage(value)
    except Exception:
        raise AbstentionValidationError("stage is unsupported") from None


def _reason(value: object) -> AbstentionReason:
    try:
        return AbstentionReason(value)
    except Exception:
        raise AbstentionValidationError("reason is unsupported") from None


def _reader_version(value: object) -> int:
    if (
        type(value) is not int
        or value < ABSTENTION_SCHEMA_VERSION
        or value > ABSTENTION_LATEST_SCHEMA_VERSION
    ):
        raise AbstentionValidationError("max_schema_version is unsupported")
    return value


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise AbstentionValidationError("payload fields are invalid")
    return fields


@dataclass(frozen=True, slots=True)
class AbstentionRecord:
    """A deterministic explanation that contains no source-media content.

    Args:
        stage: Pipeline stage at which processing stopped.
        reason: Stable reason code valid for that stage.
        schema_version: Omit to select version 1 for legacy codes, version 2
            for consent, capture, language and policy codes, or version 3 for
            the generative codes in ``GENERATIVE_ABSTENTION_REASONS``. An
            explicit version must match the code's required version.
    """

    stage: AbstentionStage
    reason: AbstentionReason
    schema_version: int | None = None

    def __post_init__(self) -> None:
        stage = _stage(self.stage)
        reason = _reason(self.reason)
        version = reason.schema_version
        if self.schema_version is not None and (
            type(self.schema_version) is not int or self.schema_version != version
        ):
            raise AbstentionValidationError("schema_version is unsupported")
        if reason not in _ALLOWED_REASONS[stage]:
            raise AbstentionValidationError("reason is not valid for stage")
        object.__setattr__(self, "schema_version", version)
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "reason", reason)

    def to_dict(self) -> dict[str, int | str]:
        """Return the fixed-shape metadata-only representation."""

        return {
            "schema_version": self.reason.schema_version,
            "stage": self.stage.value,
            "reason": self.reason.value,
        }

    def to_json(self) -> str:
        """Serialize with deterministic key order and no insignificant space."""

        return json.dumps(self.to_dict(), ensure_ascii=True, separators=(",", ":"))

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        max_schema_version: int = ABSTENTION_LATEST_SCHEMA_VERSION,
    ) -> "AbstentionRecord":
        """Parse a strict mapping without reflecting submitted values.

        Args:
            payload: Mapping with exactly ``schema_version``, ``stage`` and
                ``reason``.
            max_schema_version: Newest wire version the caller understands.
                A reader pinned to an older version refuses newer records, and
                codes introduced by a newer version, with the fixed error
                ``schema_version is newer than reader supports`` rather than
                relabelling them.

        Returns:
            The validated record.

        Raises:
            AbstentionValidationError: If the payload fails validation. The
                message names the failed part of the contract only.
        """

        reader = _reader_version(max_schema_version)
        if not isinstance(payload, Mapping):
            raise AbstentionValidationError("payload must be an object")
        try:
            fields = dict(payload)
        except Exception:
            raise AbstentionValidationError("payload could not be read") from None
        if frozenset(fields) != _REQUIRED_FIELDS:
            raise AbstentionValidationError("payload fields are invalid")
        version = fields["schema_version"]
        if type(version) is not int:
            raise AbstentionValidationError("schema_version is unsupported")
        if version > reader:
            raise AbstentionValidationError(_NEWER_THAN_READER)
        stage = _stage(fields["stage"])
        reason = _reason(fields["reason"])
        if reason.schema_version > reader:
            raise AbstentionValidationError(_NEWER_THAN_READER)
        return cls(schema_version=version, stage=stage, reason=reason)

    @classmethod
    def from_json(
        cls,
        payload: str | bytes | bytearray,
        *,
        max_schema_version: int = ABSTENTION_LATEST_SCHEMA_VERSION,
    ) -> "AbstentionRecord":
        """Parse strict JSON without including rejected content in errors.

        Args:
            payload: Compact or pretty JSON object text.
            max_schema_version: Newest wire version the caller understands;
                see :meth:`from_dict`.

        Returns:
            The validated record.

        Raises:
            AbstentionValidationError: If the payload is not strict JSON or
                fails record validation.
        """

        reader = _reader_version(max_schema_version)
        try:
            parsed = json.loads(payload, object_pairs_hook=_strict_object)
        except AbstentionValidationError:
            raise
        except Exception:
            raise AbstentionValidationError("payload is not valid JSON") from None
        return cls.from_dict(parsed, max_schema_version=reader)
