"""Versioned, content-free metadata for benchmark submissions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from importlib import resources
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from openmed.core.errors import InputError

SUBMISSION_VERSION = "openmed.eval.submission.v1"
SCHEMA_ID = "https://openmed.dev/schemas/benchmark-submission/1.0.0"


class BenchmarkSubmissionError(InputError):
    """Raised for invalid submission metadata without exposing input values."""


def _schema() -> dict[str, Any]:
    return json.loads(
        resources.files("openmed.core.schemas.json")
        .joinpath("benchmark_submission.schema.json")
        .read_text(encoding="utf-8")
    )


def _validate(value: Any) -> None:
    if not Draft202012Validator(_schema()).is_valid(value):
        raise BenchmarkSubmissionError("invalid_submission")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkSubmissionError("duplicate_submission_key")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True, repr=False)
class SubmissionSystemCard:
    """Identifiers and numeric metadata for the immutable evaluated system."""

    model_id: str
    revision: str
    license: str
    parameter_count: int
    runtime: str


@dataclass(frozen=True, slots=True, repr=False)
class SubmissionConflictOfInterest:
    """Explicit conflict declaration, without a free-text explanation field."""

    maintainer_submission: bool
    declared_conflict: bool


@dataclass(frozen=True, slots=True, repr=False)
class BenchmarkSubmission:
    """Validated submission metadata; no predictions or patient data are read."""

    pack_id: str
    pack_version: str
    submitter: str
    system_card: SubmissionSystemCard
    sealed_manifest_digest: str
    prediction_cassette_ref: str
    prediction_cassette_digest: str
    training_data_manifest_digest: str
    conflict_of_interest: SubmissionConflictOfInterest
    schema_version: str = field(default=SUBMISSION_VERSION, kw_only=True)

    def __post_init__(self) -> None:
        if (
            type(self.system_card) is not SubmissionSystemCard
            or type(self.conflict_of_interest) is not SubmissionConflictOfInterest
        ):
            raise BenchmarkSubmissionError("invalid_submission")
        if type(self.system_card.parameter_count) is not int:
            raise BenchmarkSubmissionError("invalid_submission")
        _validate(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return the submission metadata as a fresh JSON-ready object."""
        return asdict(self)

    def to_json(self) -> str:
        """Return canonical JSON with deterministic key ordering."""
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )

    @property
    def digest(self) -> str:
        """SHA-256 digest of the canonical metadata, not of artifact contents."""
        return "sha256:" + hashlib.sha256(self.to_json().encode("ascii")).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BenchmarkSubmission:
        """Parse a closed submission object, rejecting unknown fields."""
        if not isinstance(value, Mapping):
            raise BenchmarkSubmissionError("invalid_submission")
        data = dict(value)
        _validate(data)
        card = dict(data["system_card"])
        # JSON Schema treats an integral JSON number as an integer. Normalize
        # its representation so canonical metadata has one digest.
        card["parameter_count"] = int(card["parameter_count"])
        data["system_card"] = SubmissionSystemCard(**card)
        data["conflict_of_interest"] = SubmissionConflictOfInterest(
            **data["conflict_of_interest"]
        )
        return cls(**data)

    @classmethod
    def from_json(cls, payload: str) -> BenchmarkSubmission:
        """Decode a JSON submission without accepting duplicate object keys."""
        try:
            data = json.loads(payload, object_pairs_hook=_unique_object)
        except BenchmarkSubmissionError:
            raise
        except (TypeError, json.JSONDecodeError):
            raise BenchmarkSubmissionError("invalid_submission_json") from None
        if not isinstance(data, dict):
            raise BenchmarkSubmissionError("invalid_submission")
        return cls.from_dict(data)


def register_schema_contracts(registry: Any) -> None:
    """Register the packaged benchmark submission contract."""
    from openmed.core.schemas.contract_registry import SchemaContract

    registry.register(
        SchemaContract(
            name="benchmark_submission",
            schema_id=SCHEMA_ID,
            owner="evaluation",
            stability="experimental",
            declared_version=SUBMISSION_VERSION,
            kind="file",
            source="openmed/core/schemas/json/benchmark_submission.schema.json",
        )
    )
