"""Pydantic schemas for the OpenMed REST service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import StrictStr

from openmed.clinical.grounding.systems import SYSTEM_URIS, canonical_system
from openmed.core.policy import canonical_policy_name
from openmed.interop.tools import (
    AnalyzeTextArgs,
    DeidentifyArgs,
    ExtractPIIArgs,
    PIILanguage,
    UnloadModelArgs,
)
from openmed.structured.decision import (
    DECISION_COMPATIBILITY_POLICY,
    DEFAULT_CALIBRATION_ID,
    decision_request_schema,
)
from openmed.structured.decision import (
    DECISION_SCHEMA_VERSION as DECISION_SCHEMA_VERSION,
)
from openmed.structured.decision import (
    MAX_CONFIGURABLE_INPUT_CHARS as DECISION_MAX_CONFIGURABLE_INPUT_CHARS,
)
from openmed.structured.decision import (
    MAX_INPUT_CHARS as DECISION_MAX_INPUT_CHARS,
)
from openmed.structured.decision import (
    MAX_OPTIONS as DECISION_MAX_OPTIONS,
)
from openmed.structured.decision import (
    MAX_QUESTIONS as DECISION_MAX_QUESTIONS,
)
from openmed.structured.decision import (
    MAX_TIMEOUT_MS as DECISION_MAX_TIMEOUT_MS,
)
from openmed.structured.decision import (
    MIN_TIMEOUT_MS as DECISION_MIN_TIMEOUT_MS,
)
from openmed.structured.decision_interop import (
    MAX_MODEL_ID_CHARS as DECISION_MAX_MODEL_ID_CHARS,
)
from openmed.structured.decision_interop import (
    DecisionRequestShape,
    DecisionRequestShapeError,
    decision_request_shape,
    openai_decisions_request_schema,
)
from openmed.utils.gateway import normalize_text, validate_language
from openmed.utils.validation import (
    validate_confidence_threshold,
)
from openmed.utils.validation import (
    validate_model_name as validate_model_name,
)

from .keep_alive import parse_keep_alive
from .limits import get_max_text_length

try:
    from pydantic import (
        BaseModel,
        ConfigDict,
        Discriminator,
        Field,
        Tag,
        field_validator,
        model_validator,
    )

    PYDANTIC_V2 = True
except ImportError:  # pragma: no cover
    from pydantic import BaseModel, Field, root_validator, validator

    ConfigDict = None  # type: ignore[assignment]
    Discriminator = None  # type: ignore[assignment]
    Tag = None  # type: ignore[assignment]
    field_validator = None  # type: ignore[assignment]
    model_validator = None  # type: ignore[assignment]
    PYDANTIC_V2 = False


_DEFAULT_PII_MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
_DEFAULT_STREAM_CHUNK_SIZE = 1024
_DEFAULT_STREAM_WINDOW_CHARS = 4096
_DEFAULT_STREAM_TOKENIZER_CONTEXT_CHARS = 128
_DEFAULT_STREAM_MAX_ENTITY_CHARS = 512
_DEFAULT_GROUNDING_SYSTEMS = ["rxnorm", "icd10cm", "loinc", "hpo"]
KeepAliveValue = Union[int, float, str]
# Server-owned ceilings for caller-tuned bulk and SMART job settings. Callers
# may lower these, never raise them: they bound parallel downloads, buffered
# resources and how often a remote FHIR server is polled.
BULK_MAX_INFLIGHT_DOWNLOADS = 16
BULK_MAX_BUFFERED_RESOURCES = 1000
BULK_MIN_POLL_INTERVAL_SECONDS = 1.0
BULK_MAX_POLL_INTERVAL_SECONDS = 300.0
BULK_MAX_REQUEST_TIMEOUT_SECONDS = 300.0


def _normalize_text(value: Any) -> str:
    # Route through the shared gateway so REST requests validate text identically
    # to the library and MCP surfaces: same character cap (still driven by
    # ``OPENMED_SERVICE_MAX_TEXT_LENGTH``), plus byte-size and UTF-8 encoding
    # guardrails. Errors never echo the (possibly PHI) text.
    return normalize_text(value)


def _normalize_pii_language(value: Any) -> str:
    """Normalize API PII languages through the shared gateway."""
    return validate_language(value, include_national_id=False)


def _normalize_model_name(value: str) -> str:
    # The service runtime enforces its operator-declared served set. Request
    # parsing must never expand or probe caller-selected filesystem paths.
    return value


def _normalize_confidence_threshold(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return validate_confidence_threshold(value)


def _normalize_policy_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    return canonical_policy_name(str(value))


def _normalize_gateway_policy(value: Any) -> str:
    if value is None:
        return "strict"
    normalized = str(value).strip()
    if not normalized:
        raise ValueError("Policy must not be blank")
    return normalized


def _normalize_entity_categories(value: Any) -> list[str]:
    from .privacy_gateway import normalize_entity_category

    if value is None:
        return []
    if isinstance(value, str):
        raw_values = [item.strip() for item in value.split(",")]
    elif isinstance(value, Sequence):
        raw_values = [str(item).strip() for item in value]
    else:
        raise ValueError("Entity categories must be a list of strings")

    categories = {
        normalize_entity_category(item) for item in raw_values if item.strip()
    }
    return sorted(categories)


def _normalize_webhook_url(value: Any) -> str:
    if value is None:
        raise ValueError("Webhook URL is required")
    normalized = str(value).strip()
    if not normalized:
        raise ValueError("Webhook URL must not be blank")
    if not normalized.startswith(("http://", "https://")):
        raise ValueError("Webhook URL must start with http:// or https://")
    from .egress import EgressDestinationError, parse_destination

    try:
        parse_destination(normalized)
    except EgressDestinationError as exc:
        raise ValueError(
            "Webhook URL must be an absolute URL with a valid host and port and "
            f"no user information ({exc.reason_code})"
        ) from None
    return normalized


def _normalize_webhook_secret(value: Any) -> str:
    if value is None:
        raise ValueError("Webhook secret is required")
    normalized = str(value)
    if not normalized:
        raise ValueError("Webhook secret must not be blank")
    return normalized


def _normalize_document_id(value: Any) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _validate_job_documents(value: list[Any]) -> list[Any]:
    if not value:
        raise ValueError("At least one document is required")
    return value


def _validate_keep_alive_value(value: Any) -> Any:
    parse_keep_alive(value)
    return value


def _normalize_nonblank_string(value: Any, field_name: str) -> str:
    if value is None:
        raise ValueError(f"{field_name} is required")
    if not isinstance(value, str):
        value = str(value)
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank")
    return value


def _normalize_optional_nonblank_string(value: Any, field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _normalize_nonblank_string(value, field_name)


def _normalize_records_jsonl(value: Any) -> str:
    if value is None:
        raise ValueError("records_jsonl is required")
    if not isinstance(value, str):
        raise ValueError("records_jsonl must be a string")
    if not value.strip():
        raise ValueError("records_jsonl must not be blank")
    max_text_length = get_max_text_length()
    if len(value) > max_text_length:
        raise ValueError(
            f"records_jsonl exceeds the maximum length of {max_text_length} characters"
        )
    return value


def _normalize_optional_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    return _normalize_text(value)


def _normalize_grounding_systems(value: Any) -> list[str]:
    if value is None:
        return list(_DEFAULT_GROUNDING_SYSTEMS)
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, Sequence):
        values = list(value)
    else:
        raise ValueError("systems must be a list of vocabulary names")
    systems = [canonical_system(str(item)) for item in values if str(item).strip()]
    if not systems:
        raise ValueError("systems must contain at least one vocabulary")
    if any(system not in SYSTEM_URIS for system in systems):
        raise ValueError("systems contains an unsupported grounding vocabulary")
    return list(dict.fromkeys(systems))


def _normalize_grounding_language(value: Any) -> str:
    if value is None:
        return "en"
    normalized = str(value).strip().casefold()
    if not normalized:
        raise ValueError("lang must be a non-empty language string")
    return normalized


def _normalize_grounding_language_alias(values: Any) -> Any:
    if not isinstance(values, Mapping) or "lang" not in values:
        return values
    normalized = dict(values)
    language = normalized.pop("lang")
    source_language = normalized.get("source_language")
    if source_language is not None and _normalize_grounding_language(
        source_language
    ) != _normalize_grounding_language(language):
        raise ValueError("lang and source_language must match when both are provided")
    normalized["source_language"] = language
    return normalized


def _normalize_grounding_entities(value: Any) -> Optional[list[dict[str, Any]]]:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("entities must be a list of objects")
    entities: list[dict[str, Any]] = []
    for index, entity in enumerate(value):
        if not isinstance(entity, dict):
            raise ValueError(f"entity at index {index} must be an object")
        entities.append(dict(entity))
    if not entities:
        raise ValueError("entities must contain at least one object")
    return entities


def _normalize_phenotype(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("phenotype must be an object")
    if not value:
        raise ValueError("phenotype must not be empty")
    return value


def _normalize_shift_dates_payload(values: dict[str, Any]) -> dict[str, Any]:
    method = values.get("method", "mask")
    shift_dates = values.get("shift_dates")
    date_shift_days = values.get("date_shift_days")

    if shift_dates is True and method != "shift_dates":
        values["method"] = "shift_dates"
        method = "shift_dates"
    elif shift_dates is False and method == "shift_dates":
        raise ValueError("shift_dates=false conflicts with method='shift_dates'")

    if date_shift_days is not None and method != "shift_dates":
        raise ValueError("date_shift_days requires method='shift_dates'")

    return values


class _StrictModel(BaseModel):
    """Base model that rejects unknown fields."""

    if ConfigDict is not None:
        model_config = ConfigDict(extra="forbid")
    else:  # pragma: no cover

        class Config:
            extra = "forbid"
            allow_population_by_field_name = True

    if PYDANTIC_V2:

        @field_validator("lang", mode="before", check_fields=False)
        @classmethod
        def _validate_pii_language(cls, value: Any) -> str:
            return _normalize_pii_language(value)

    else:  # pragma: no cover

        @validator("lang", pre=True, check_fields=False)
        def _validate_pii_language(cls, value: Any) -> str:
            return _normalize_pii_language(value)


if PYDANTIC_V2:

    class AnalyzeRequest(AnalyzeTextArgs):
        """Request schema for /analyze."""

        keep_alive: Optional[KeepAliveValue] = None

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @field_validator("keep_alive", mode="before")
        @classmethod
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class PIIExtractRequest(ExtractPIIArgs):
        """Request schema for /pii/extract."""

        keep_alive: Optional[KeepAliveValue] = None

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @field_validator("lang", mode="before")
        @classmethod
        def _validate_language(cls, value: Any) -> str:
            return _normalize_pii_language(value)

        @field_validator("keep_alive", mode="before")
        @classmethod
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class PIIExtractStreamRequest(PIIExtractRequest):
        """Request schema for /pii/extract/stream."""

        chunk_size: int = Field(default=_DEFAULT_STREAM_CHUNK_SIZE, ge=1, le=32768)
        window_chars: int = Field(default=_DEFAULT_STREAM_WINDOW_CHARS, ge=64)
        tokenizer_context_chars: int = Field(
            default=_DEFAULT_STREAM_TOKENIZER_CONTEXT_CHARS,
            ge=0,
        )
        max_entity_chars: int = Field(
            default=_DEFAULT_STREAM_MAX_ENTITY_CHARS,
            ge=1,
        )
        include_text: bool = True

    class PIIDeidentifyRequest(DeidentifyArgs):
        """Request schema for /pii/deidentify."""

        keep_alive: Optional[KeepAliveValue] = None

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @field_validator("lang", mode="before")
        @classmethod
        def _validate_language(cls, value: Any) -> str:
            return _normalize_pii_language(value)

        @field_validator("keep_alive", mode="before")
        @classmethod
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class PrivacyGatewayRequest(_StrictModel):
        """Request schema for /privacy-gateway/complete."""

        text: str
        model_name: str = _DEFAULT_PII_MODEL
        confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
        detector_confidence_floor: float = Field(default=0.0, ge=0.0, le=1.0)
        policy: str = "strict"
        disallowed_entity_categories: list[str] = Field(default_factory=list)
        use_smart_merging: bool = True
        lang: PIILanguage = "en"
        normalize_accents: Optional[bool] = None
        keep_alive: Optional[KeepAliveValue] = None

        @field_validator("text", mode="before")
        @classmethod
        def _validate_text(cls, value: Any) -> str:
            return _normalize_text(value)

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @field_validator("confidence_threshold", "detector_confidence_floor")
        @classmethod
        def _validate_confidence_threshold(cls, value: float) -> float:
            normalized = _normalize_confidence_threshold(value)
            if normalized is None:
                raise ValueError("confidence_threshold must not be None")
            return normalized

        @field_validator("policy", mode="before")
        @classmethod
        def _validate_gateway_policy(cls, value: Any) -> str:
            return _normalize_gateway_policy(value)

        @field_validator("disallowed_entity_categories", mode="before")
        @classmethod
        def _validate_disallowed_entity_categories(cls, value: Any) -> list[str]:
            return _normalize_entity_categories(value)

        @field_validator("keep_alive", mode="before")
        @classmethod
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class ModelUnloadRequest(UnloadModelArgs):
        """Request schema for /models/unload."""

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: Optional[str]) -> Optional[str]:
            return value

    class SMARTBackendIngestionRequest(_StrictModel):
        """Request schema for starting SMART backend-services ingestion."""

        fhir_base_url: str
        token_url: str
        client_id: str
        private_key_pem: str
        output_dir: str
        checkpoint_path: Optional[str] = None
        key_id: Optional[str] = None
        scope: str = "system/*.read"
        export_path: str = "$export"
        max_inflight_downloads: int = Field(
            default=2, ge=1, le=BULK_MAX_INFLIGHT_DOWNLOADS
        )
        poll_interval_seconds: float = Field(
            default=1.0,
            ge=BULK_MIN_POLL_INTERVAL_SECONDS,
            le=BULK_MAX_POLL_INTERVAL_SECONDS,
        )
        request_timeout_seconds: float = Field(
            default=30.0, gt=0.0, le=BULK_MAX_REQUEST_TIMEOUT_SECONDS
        )
        policy: Optional[str] = "hipaa_safe_harbor"
        method: Literal["mask", "remove", "replace", "hash", "shift_dates"] = "replace"
        model_name: str = _DEFAULT_PII_MODEL
        confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

        use_smart_merging: bool = True
        use_safety_sweep: bool = True
        lang: PIILanguage = "en"
        normalize_accents: Optional[bool] = None
        keep_alive: Optional[KeepAliveValue] = None

        @field_validator(
            "fhir_base_url",
            "token_url",
            "client_id",
            "private_key_pem",
            "output_dir",
            "scope",
            "export_path",
            mode="before",
        )
        @classmethod
        def _validate_required_text(cls, value: Any, info: Any) -> str:
            return _normalize_nonblank_string(value, info.field_name)

        @field_validator("checkpoint_path", "key_id", mode="before")
        @classmethod
        def _validate_optional_text(cls, value: Any, info: Any) -> Optional[str]:
            return _normalize_optional_nonblank_string(value, info.field_name)

        @field_validator("policy", mode="before")
        @classmethod
        def _validate_policy(cls, value: Any) -> Optional[str]:
            return _normalize_policy_name(value)

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @field_validator("confidence_threshold")
        @classmethod
        def _validate_confidence_threshold(cls, value: float) -> float:
            normalized = _normalize_confidence_threshold(value)
            if normalized is None:
                raise ValueError("confidence_threshold must be a valid number")
            return normalized

        @field_validator("keep_alive", mode="before")
        @classmethod
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class JobWebhookRequest(_StrictModel):
        """Webhook callback configuration for async jobs."""

        url: str
        secret: str
        max_attempts: int = Field(default=3, ge=1, le=10)
        backoff_seconds: float = Field(default=0.5, ge=0.0, le=60.0)

        @field_validator("url", mode="before")
        @classmethod
        def _validate_url(cls, value: Any) -> str:
            return _normalize_webhook_url(value)

        @field_validator("secret", mode="before")
        @classmethod
        def _validate_secret(cls, value: Any) -> str:
            return _normalize_webhook_secret(value)

    class DeidentifyJobDocument(_StrictModel):
        """One document in an async de-identification job."""

        text: str
        id: Optional[str] = None

        @field_validator("text", mode="before")
        @classmethod
        def _validate_text(cls, value: Any) -> str:
            return _normalize_text(value)

        @field_validator("id", mode="before")
        @classmethod
        def _validate_id(cls, value: Any) -> Optional[str]:
            return _normalize_document_id(value)

    class DeidentifyJobRequest(_StrictModel):
        """Request schema for POST /jobs."""

        documents: list[DeidentifyJobDocument]
        subject_ref_digest: Optional[StrictStr] = Field(
            default=None, pattern=r"^(?:hmac-)?sha256:[0-9a-f]{64}$"
        )
        webhook: Optional[JobWebhookRequest] = None
        method: Literal["mask", "remove", "replace", "hash", "shift_dates"] = "mask"
        model_name: str = _DEFAULT_PII_MODEL
        confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
        keep_year: bool = False
        shift_dates: Optional[bool] = Field(
            default=None, json_schema_extra={"deprecated": True}
        )
        date_shift_days: Optional[int] = None
        keep_mapping: bool = False
        policy: Optional[str] = None
        use_smart_merging: bool = True
        use_safety_sweep: bool = True
        lang: PIILanguage = "en"
        normalize_accents: Optional[bool] = None
        keep_alive: Optional[KeepAliveValue] = None
        payload_retention_seconds: Optional[int] = Field(default=None, ge=1)

        @field_validator("documents", mode="before")
        @classmethod
        def _validate_documents(cls, value: Any) -> list[DeidentifyJobDocument]:
            if not isinstance(value, list):
                raise ValueError("documents must be a list")
            _validate_job_documents(value)
            return [
                item
                if isinstance(item, DeidentifyJobDocument)
                else DeidentifyJobDocument(**item)
                for item in value
            ]

        @field_validator("webhook", mode="before")
        @classmethod
        def _validate_webhook(cls, value: Any) -> Optional[JobWebhookRequest]:
            if value is None or isinstance(value, JobWebhookRequest):
                return value
            if isinstance(value, dict):
                return JobWebhookRequest(**value)
            raise ValueError("webhook must be an object")

        @field_validator("model_name")
        @classmethod
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @field_validator("confidence_threshold")
        @classmethod
        def _validate_confidence_threshold(cls, value: float) -> float:
            normalized = _normalize_confidence_threshold(value)
            if normalized is None:
                raise ValueError("confidence_threshold must be a valid number")
            return normalized

        @field_validator("policy", mode="before")
        @classmethod
        def _validate_policy(cls, value: Any) -> Optional[str]:
            return _normalize_policy_name(value)

        @field_validator("keep_alive", mode="before")
        @classmethod
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

        @model_validator(mode="after")
        def _validate_shift_dates(self) -> "DeidentifyJobRequest":
            values = _normalize_shift_dates_payload(
                {
                    "method": self.method,
                    "shift_dates": self.shift_dates,
                    "date_shift_days": self.date_shift_days,
                }
            )
            for field_name, value in values.items():
                setattr(self, field_name, value)
            return self

    class OmopLoadRequest(_StrictModel):
        """Request schema for /omop/load."""

        records_jsonl: str
        vocabulary_version: Optional[str] = None
        validate_constraints: bool = False
        completeness_floor: float | None = Field(default=None, ge=0.0, le=1.0)
        required_fields: list[str] = Field(default_factory=list)

        @field_validator("records_jsonl", mode="before")
        @classmethod
        def _validate_records_jsonl(cls, value: Any) -> str:
            return _normalize_records_jsonl(value)

        @field_validator("vocabulary_version", mode="before")
        @classmethod
        def _validate_vocabulary_version(cls, value: Any) -> Optional[str]:
            return _normalize_optional_nonblank_string(value, "vocabulary_version")

    class ProfileRequest(_StrictModel):
        """Request schema for the PHI-free quality profile route."""

        records_jsonl: str
        completeness_floor: float = Field(default=0.0, ge=0.0, le=1.0)
        required_fields: list[str] = Field(default_factory=list)
        athena_index: Optional[dict[str, Any]] = None

        @field_validator("records_jsonl", mode="before")
        @classmethod
        def _validate_records_jsonl(cls, value: Any) -> str:
            return _normalize_records_jsonl(value)

    class GroundRequest(_StrictModel):
        """Request schema for the offline terminology grounding route."""

        text: Optional[str] = None
        entities: Optional[list[dict[str, Any]]] = None
        systems: list[str] = Field(
            default_factory=lambda: list(_DEFAULT_GROUNDING_SYSTEMS)
        )
        source_language: str = "en"
        top_k: int = Field(default=5, ge=1, le=50)
        offline: bool = True

        @property
        def lang(self) -> str:
            """Return the grounding facade language argument."""

            return self.source_language

        @field_validator("text", mode="before")
        @classmethod
        def _validate_text(cls, value: Any) -> Optional[str]:
            return _normalize_optional_text(value)

        @field_validator("entities", mode="before")
        @classmethod
        def _validate_entities(cls, value: Any) -> Optional[list[dict[str, Any]]]:
            return _normalize_grounding_entities(value)

        @field_validator("systems", mode="before")
        @classmethod
        def _validate_systems(cls, value: Any) -> list[str]:
            return _normalize_grounding_systems(value)

        @field_validator("source_language", mode="before")
        @classmethod
        def _validate_source_language(cls, value: Any) -> str:
            return _normalize_grounding_language(value)

        @model_validator(mode="before")
        @classmethod
        def _validate_language_alias(cls, values: Any) -> Any:
            return _normalize_grounding_language_alias(values)

        @model_validator(mode="after")
        def _validate_inputs(self) -> "GroundRequest":
            if self.text is None and not self.entities:
                raise ValueError("provide text or at least one entity")
            return self

else:

    class AnalyzeRequest(AnalyzeTextArgs):
        """Request schema for /analyze."""

        keep_alive: Optional[KeepAliveValue] = None

        @validator("model_name")
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @validator("keep_alive", pre=True)
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class PIIExtractRequest(ExtractPIIArgs):
        """Request schema for /pii/extract."""

        keep_alive: Optional[KeepAliveValue] = None

        @validator("model_name")
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @validator("lang", pre=True)
        def _validate_language(cls, value: Any) -> str:
            return _normalize_pii_language(value)

        @validator("keep_alive", pre=True)
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class PIIExtractStreamRequest(PIIExtractRequest):
        """Request schema for /pii/extract/stream."""

        chunk_size: int = Field(default=_DEFAULT_STREAM_CHUNK_SIZE, ge=1, le=32768)
        window_chars: int = Field(default=_DEFAULT_STREAM_WINDOW_CHARS, ge=64)
        tokenizer_context_chars: int = Field(
            default=_DEFAULT_STREAM_TOKENIZER_CONTEXT_CHARS,
            ge=0,
        )
        max_entity_chars: int = Field(
            default=_DEFAULT_STREAM_MAX_ENTITY_CHARS,
            ge=1,
        )
        include_text: bool = True

    class PIIDeidentifyRequest(DeidentifyArgs):
        """Request schema for /pii/deidentify."""

        keep_alive: Optional[KeepAliveValue] = None

        @validator("model_name")
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @validator("lang", pre=True)
        def _validate_language(cls, value: Any) -> str:
            return _normalize_pii_language(value)

        @validator("keep_alive", pre=True)
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class PrivacyGatewayRequest(_StrictModel):
        """Request schema for /privacy-gateway/complete."""

        text: str
        model_name: str = _DEFAULT_PII_MODEL
        confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
        detector_confidence_floor: float = Field(default=0.0, ge=0.0, le=1.0)
        policy: str = "strict"
        disallowed_entity_categories: list[str] = Field(default_factory=list)
        use_smart_merging: bool = True
        lang: PIILanguage = "en"
        normalize_accents: Optional[bool] = None
        keep_alive: Optional[KeepAliveValue] = None

        @validator("text", pre=True)
        def _validate_text(cls, value: Any) -> str:
            return _normalize_text(value)

        @validator("model_name")
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @validator("confidence_threshold", "detector_confidence_floor")
        def _validate_confidence_threshold(cls, value: float) -> float:
            normalized = _normalize_confidence_threshold(value)
            if normalized is None:
                raise ValueError("confidence_threshold must not be None")
            return normalized

        @validator("policy", pre=True)
        def _validate_gateway_policy(cls, value: Any) -> str:
            return _normalize_gateway_policy(value)

        @validator("disallowed_entity_categories", pre=True)
        def _validate_disallowed_entity_categories(cls, value: Any) -> list[str]:
            return _normalize_entity_categories(value)

        @validator("keep_alive", pre=True)
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class ModelUnloadRequest(UnloadModelArgs):
        """Request schema for /models/unload."""

        @validator("model_name")
        def _validate_model_name(cls, value: Optional[str]) -> Optional[str]:
            return value

    class SMARTBackendIngestionRequest(_StrictModel):
        """Request schema for starting SMART backend-services ingestion."""

        fhir_base_url: str
        token_url: str
        client_id: str
        private_key_pem: str
        output_dir: str
        checkpoint_path: Optional[str] = None
        key_id: Optional[str] = None
        scope: str = "system/*.read"
        export_path: str = "$export"
        max_inflight_downloads: int = Field(
            default=2, ge=1, le=BULK_MAX_INFLIGHT_DOWNLOADS
        )
        poll_interval_seconds: float = Field(
            default=1.0,
            ge=BULK_MIN_POLL_INTERVAL_SECONDS,
            le=BULK_MAX_POLL_INTERVAL_SECONDS,
        )
        request_timeout_seconds: float = Field(
            default=30.0, gt=0.0, le=BULK_MAX_REQUEST_TIMEOUT_SECONDS
        )
        policy: Optional[str] = "hipaa_safe_harbor"
        method: Literal["mask", "remove", "replace", "hash", "shift_dates"] = "replace"
        model_name: str = _DEFAULT_PII_MODEL
        confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

        use_smart_merging: bool = True
        use_safety_sweep: bool = True
        lang: PIILanguage = "en"
        normalize_accents: Optional[bool] = None
        keep_alive: Optional[KeepAliveValue] = None

        @validator(
            "fhir_base_url",
            "token_url",
            "client_id",
            "private_key_pem",
            "output_dir",
            "scope",
            "export_path",
            pre=True,
        )
        def _validate_required_text(cls, value: Any, field: Any) -> str:
            return _normalize_nonblank_string(value, field.name)

        @validator("checkpoint_path", "key_id", pre=True)
        def _validate_optional_text(cls, value: Any, field: Any) -> Optional[str]:
            return _normalize_optional_nonblank_string(value, field.name)

        @validator("policy", pre=True)
        def _validate_policy(cls, value: Any) -> Optional[str]:
            return _normalize_policy_name(value)

        @validator("model_name")
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @validator("confidence_threshold")
        def _validate_confidence_threshold(cls, value: float) -> float:
            normalized = _normalize_confidence_threshold(value)
            if normalized is None:
                raise ValueError("confidence_threshold must be a valid number")
            return normalized

        @validator("keep_alive", pre=True)
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

    class JobWebhookRequest(_StrictModel):
        """Webhook callback configuration for async jobs."""

        url: str
        secret: str
        max_attempts: int = Field(default=3, ge=1, le=10)
        backoff_seconds: float = Field(default=0.5, ge=0.0, le=60.0)

        @validator("url", pre=True)
        def _validate_url(cls, value: Any) -> str:
            return _normalize_webhook_url(value)

        @validator("secret", pre=True)
        def _validate_secret(cls, value: Any) -> str:
            return _normalize_webhook_secret(value)

    class DeidentifyJobDocument(_StrictModel):
        """One document in an async de-identification job."""

        text: str
        id: Optional[str] = None

        @validator("text", pre=True)
        def _validate_text(cls, value: Any) -> str:
            return _normalize_text(value)

        @validator("id", pre=True)
        def _validate_id(cls, value: Any) -> Optional[str]:
            return _normalize_document_id(value)

    class DeidentifyJobRequest(_StrictModel):
        """Request schema for POST /jobs."""

        documents: list[DeidentifyJobDocument]
        subject_ref_digest: Optional[StrictStr] = Field(
            default=None, regex=r"^(?:hmac-)?sha256:[0-9a-f]{64}$"
        )
        webhook: Optional[JobWebhookRequest] = None
        method: Literal["mask", "remove", "replace", "hash", "shift_dates"] = "mask"
        model_name: str = _DEFAULT_PII_MODEL
        confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
        keep_year: bool = False
        shift_dates: Optional[bool] = Field(default=None, deprecated=True)
        date_shift_days: Optional[int] = None
        keep_mapping: bool = False
        policy: Optional[str] = None
        use_smart_merging: bool = True
        use_safety_sweep: bool = True
        lang: PIILanguage = "en"
        normalize_accents: Optional[bool] = None
        keep_alive: Optional[KeepAliveValue] = None
        payload_retention_seconds: Optional[int] = Field(default=None, ge=1)

        @validator("documents", pre=True)
        def _validate_documents(cls, value: Any) -> list[DeidentifyJobDocument]:
            if not isinstance(value, list):
                raise ValueError("documents must be a list")
            _validate_job_documents(value)
            return [
                item
                if isinstance(item, DeidentifyJobDocument)
                else DeidentifyJobDocument(**item)
                for item in value
            ]

        @validator("webhook", pre=True)
        def _validate_webhook(cls, value: Any) -> Optional[JobWebhookRequest]:
            if value is None or isinstance(value, JobWebhookRequest):
                return value
            if isinstance(value, dict):
                return JobWebhookRequest(**value)
            raise ValueError("webhook must be an object")

        @validator("model_name")
        def _validate_model_name(cls, value: str) -> str:
            return _normalize_model_name(value)

        @validator("confidence_threshold")
        def _validate_confidence_threshold(cls, value: float) -> float:
            normalized = _normalize_confidence_threshold(value)
            if normalized is None:
                raise ValueError("confidence_threshold must be a valid number")
            return normalized

        @validator("policy", pre=True)
        def _validate_policy(cls, value: Any) -> Optional[str]:
            return _normalize_policy_name(value)

        @validator("keep_alive", pre=True)
        def _validate_keep_alive(cls, value: Any) -> Any:
            return _validate_keep_alive_value(value)

        @root_validator
        def _validate_shift_dates(cls, values: dict[str, Any]) -> dict[str, Any]:
            return _normalize_shift_dates_payload(values)

    class OmopLoadRequest(_StrictModel):
        """Request schema for /omop/load."""

        records_jsonl: str
        vocabulary_version: Optional[str] = None
        validate_constraints: bool = False
        completeness_floor: float | None = Field(default=None, ge=0.0, le=1.0)
        required_fields: list[str] = Field(default_factory=list)

        @validator("records_jsonl", pre=True)
        def _validate_records_jsonl(cls, value: Any) -> str:
            return _normalize_records_jsonl(value)

        @validator("vocabulary_version", pre=True)
        def _validate_vocabulary_version(cls, value: Any) -> Optional[str]:
            return _normalize_optional_nonblank_string(value, "vocabulary_version")

    class ProfileRequest(_StrictModel):
        """Request schema for the PHI-free quality profile route."""

        records_jsonl: str
        completeness_floor: float = Field(default=0.0, ge=0.0, le=1.0)
        required_fields: list[str] = Field(default_factory=list)
        athena_index: Optional[dict[str, Any]] = None

        @validator("records_jsonl", pre=True)
        def _validate_records_jsonl(cls, value: Any) -> str:
            return _normalize_records_jsonl(value)

    class GroundRequest(_StrictModel):
        """Request schema for the offline terminology grounding route."""

        text: Optional[str] = None
        entities: Optional[list[dict[str, Any]]] = None
        systems: list[str] = Field(
            default_factory=lambda: list(_DEFAULT_GROUNDING_SYSTEMS)
        )
        source_language: str = "en"
        top_k: int = Field(default=5, ge=1, le=50)
        offline: bool = True

        @property
        def lang(self) -> str:
            """Return the grounding facade language argument."""

            return self.source_language

        @validator("text", pre=True)
        def _validate_text(cls, value: Any) -> Optional[str]:
            return _normalize_optional_text(value)

        @validator("entities", pre=True)
        def _validate_entities(cls, value: Any) -> Optional[list[dict[str, Any]]]:
            return _normalize_grounding_entities(value)

        @validator("systems", pre=True)
        def _validate_systems(cls, value: Any) -> list[str]:
            return _normalize_grounding_systems(value)

        @validator("source_language", pre=True)
        def _validate_source_language(cls, value: Any) -> str:
            return _normalize_grounding_language(value)

        @root_validator(pre=True)
        def _validate_language_alias(cls, values: dict[str, Any]) -> dict[str, Any]:
            return _normalize_grounding_language_alias(values)

        @root_validator
        def _validate_inputs(cls, values: dict[str, Any]) -> dict[str, Any]:
            if values.get("text") is None and not values.get("entities"):
                raise ValueError("provide text or at least one entity")
            return values


DecisionModeValue = Literal[
    "fixed_choice",
    "boolean_choice",
    "ordered_preference",
    "scalar_score",
    "multi_label",
    "question_set",
]


def _decision_list_field(maximum: int, *, optional: bool = False) -> Any:
    constraints = {"max_length": maximum} if PYDANTIC_V2 else {"max_items": maximum}
    if optional:
        return Field(default=None, **constraints)
    return Field(default_factory=list, **constraints)


def _decision_options_field() -> Any:
    return _decision_list_field(DECISION_MAX_OPTIONS)


def _check_decision_input_bound(input_text: Any, max_input_chars: Any) -> None:
    """Keep the 1.0.0 input bound unless a request raises it explicitly."""

    if (
        max_input_chars is None
        and isinstance(input_text, str)
        and len(input_text) > DECISION_MAX_INPUT_CHARS
    ):
        raise ValueError(
            f"input_text exceeds {DECISION_MAX_INPUT_CHARS} characters; "
            "set max_input_chars to raise the bound"
        )


class SystemOneRequest(_StrictModel):
    """Text or structured state and named questions for protected local decisions."""

    state: str | dict[str, Any] | list[Any] = Field(..., repr=False)
    questions: dict[str, dict[str, Any]] = Field(..., repr=False)


class FixedOptionDecisionRequest(_StrictModel):
    """Canonical bounded request for ``POST /v1/decisions``.

    The OpenAPI component is the canonical decision request schema; the core
    contract performs the full validation, including question sets.
    """

    mode: DecisionModeValue
    input_text: str = Field(
        min_length=1,
        max_length=DECISION_MAX_CONFIGURABLE_INPUT_CHARS,
    )
    options: list[str] = _decision_options_field()
    namespace: str = "default"
    purpose: str = "care_review"
    calibration_id: str = DEFAULT_CALIBRATION_ID
    timeout_ms: int = Field(
        default=5000,
        ge=DECISION_MIN_TIMEOUT_MS,
        le=DECISION_MAX_TIMEOUT_MS,
    )
    schema_version: Optional[Literal["1.0.0", "1.1.0", "1.2.0"]] = None
    compatibility_policy: Literal["same_major"] = DECISION_COMPATIBILITY_POLICY
    question_id: Optional[str] = None
    instructions: Optional[str] = None
    option_descriptions: Optional[list[Optional[str]]] = _decision_list_field(
        DECISION_MAX_OPTIONS,
        optional=True,
    )
    levels: list[str] = _decision_list_field(DECISION_MAX_OPTIONS)
    questions: list[dict[str, Any]] = _decision_list_field(DECISION_MAX_QUESTIONS)
    media: list[dict[str, Any]] = Field(
        default_factory=list,
        repr=False,
        **({"max_length": 4} if PYDANTIC_V2 else {"max_items": 4}),
    )
    input_format: Literal["text", "json"] = "text"
    max_input_chars: Optional[int] = Field(
        default=None,
        ge=1,
        le=DECISION_MAX_CONFIGURABLE_INPUT_CHARS,
    )

    if PYDANTIC_V2:
        model_config = ConfigDict(
            extra="forbid",
            json_schema_extra=decision_request_schema(),
        )

        @model_validator(mode="after")
        def _validate_input_bound(self) -> "FixedOptionDecisionRequest":
            _check_decision_input_bound(self.input_text, self.max_input_chars)
            return self

    else:  # pragma: no cover

        class Config:
            extra = "forbid"
            schema_extra = decision_request_schema()

        @root_validator
        def _validate_input_bound(cls, values: dict[str, Any]) -> dict[str, Any]:
            _check_decision_input_bound(
                values.get("input_text"),
                values.get("max_input_chars"),
            )
            return values


class OpenAIDecisionsRequest(_StrictModel):
    """Text-only OpenAI-compatible Decisions body for ``POST /v1/decisions``.

    The OpenAPI component is the canonical OpenAI-compatible request schema.
    The converter performs the full validation of each question; the service
    applies the default policy fields and input bound.
    """

    model: str = Field(min_length=1, max_length=DECISION_MAX_MODEL_ID_CHARS)
    input: str = Field(min_length=1, max_length=DECISION_MAX_INPUT_CHARS, repr=False)
    questions: list[dict[str, Any]] = Field(
        repr=False,
        **(
            {"min_length": 1, "max_length": DECISION_MAX_QUESTIONS}
            if PYDANTIC_V2
            else {"min_items": 1, "max_items": DECISION_MAX_QUESTIONS}
        ),
    )

    if PYDANTIC_V2:
        model_config = ConfigDict(
            extra="forbid",
            json_schema_extra=openai_decisions_request_schema(),
        )
    else:  # pragma: no cover

        class Config:
            extra = "forbid"
            schema_extra = openai_decisions_request_schema()


_DECISION_REQUEST_MODELS: dict[DecisionRequestShape, type[_StrictModel]] = {
    DecisionRequestShape.OPENMED: FixedOptionDecisionRequest,
    DecisionRequestShape.OPENAI_DECISIONS: OpenAIDecisionsRequest,
}


def _decision_body_shape(value: Any) -> Optional[str]:
    """Return the ``POST /v1/decisions`` union tag of a body or parsed model.

    ``None`` marks a body without one recognisable shape; the route refuses
    those bodies with a controlled error before validation reaches this tag.
    """

    for shape, model in _DECISION_REQUEST_MODELS.items():
        if isinstance(value, model):
            return shape.value
    if not isinstance(value, Mapping):
        return None
    try:
        return decision_request_shape(value).value
    except DecisionRequestShapeError:
        return None


if PYDANTIC_V2:
    DecisionsRequestBody = Annotated[
        Union[
            Annotated[
                FixedOptionDecisionRequest,
                Tag(DecisionRequestShape.OPENMED.value),
            ],
            Annotated[
                OpenAIDecisionsRequest,
                Tag(DecisionRequestShape.OPENAI_DECISIONS.value),
            ],
        ],
        Discriminator(
            _decision_body_shape,
            custom_error_type="decision_body_type",
            custom_error_message="Input should be a decision request object",
        ),
    ]
else:  # pragma: no cover
    DecisionsRequestBody = Union[  # type: ignore[misc]
        FixedOptionDecisionRequest,
        OpenAIDecisionsRequest,
    ]


class GroundCandidateResponse(_StrictModel):
    """One coded terminology candidate in a grounding response."""

    system: str
    system_uri: Optional[str] = None
    code: str
    display: str
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    source_language: str
    source: str
    matched_alias: Optional[str] = None
    match_kind: Optional[str] = None
    vocab_version: Optional[str] = None


class GroundedSpanResponse(_StrictModel):
    """One grounded source span with provenance and ranked candidates."""

    text: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    system: Optional[str] = None
    system_uri: Optional[str] = None
    code: Optional[str] = None
    display: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    cui: Optional[str] = None
    codes: dict[str, str]
    score: float = Field(ge=0.0, le=1.0)
    calibrated_score: Optional[float] = None
    abstained: bool
    provenance: dict[str, Any]
    canonical_label: Optional[str] = None
    assertion: Optional[dict[str, Any]] = None
    source_language: str
    candidates: list[GroundCandidateResponse]
    alternatives: list[GroundCandidateResponse]
    ranked_alternatives: list[GroundCandidateResponse]
    section: Optional[str] = None
    section_context: Optional[str] = None
    snapshot_provenance: dict[str, dict[str, Any]]
    metadata: dict[str, Any]


class GroundResponse(_StrictModel):
    """Response schema mirroring the grounding facade's span result shape."""

    schema_version: Literal["openmed.grounding.v1"]
    offline: bool
    systems: list[str]
    snapshots: dict[str, dict[str, Any]]
    results: list[GroundedSpanResponse]


class FHIRBulkExportRequest(_StrictModel):
    """Request schema for local or SMART-backed Bulk Data jobs.

    ``input_dir``/``source_dir`` select the offline local gateway. When they
    are omitted, the SMART backend-service fields are required by the service
    layer. Credential fields are accepted only for the duration of a job and
    are never returned in status payloads.
    """

    input_dir: Optional[str] = None
    source_dir: Optional[str] = None
    output_dir: str
    checkpoint_path: Optional[str] = None
    policy: str = "hipaa_safe_harbor"
    method: Literal["mask", "remove", "replace", "hash", "shift_dates"] = "replace"
    max_buffered_resources: int = Field(default=1, ge=1, le=BULK_MAX_BUFFERED_RESOURCES)
    max_inflight_downloads: int = Field(default=2, ge=1, le=BULK_MAX_INFLIGHT_DOWNLOADS)
    poll_interval_seconds: float = Field(
        default=1.0,
        ge=BULK_MIN_POLL_INTERVAL_SECONDS,
        le=BULK_MAX_POLL_INTERVAL_SECONDS,
    )
    request_timeout_seconds: float = Field(
        default=30.0, gt=0.0, le=BULK_MAX_REQUEST_TIMEOUT_SECONDS
    )
    fhir_base_url: Optional[str] = None
    token_url: Optional[str] = None
    client_id: Optional[str] = None
    private_key_pem: Optional[str] = None
    key_id: Optional[str] = None
    scope: str = "system/*.read"
    export_path: str = "$export"
    model_name: str = _DEFAULT_PII_MODEL
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    use_smart_merging: bool = True
    use_safety_sweep: bool = True
    lang: PIILanguage = "en"
    normalize_accents: Optional[bool] = None
    keep_alive: Optional[KeepAliveValue] = None


class FHIRBulkImportRequest(FHIRBulkExportRequest):
    """Request schema for the local Bulk Data import-compatible route."""


class ConceptAncestorRequest(_StrictModel):
    """One caller-supplied concept hierarchy edge."""

    ancestor_concept_id: int = Field(gt=0)
    descendant_concept_id: int = Field(gt=0)


class CohortResolveRequest(_StrictModel):
    """Request schema for in-memory ``POST /cohort/resolve``."""

    phenotype: dict[str, Any]
    records_jsonl: str
    concept_ancestors: list[ConceptAncestorRequest] = Field(default_factory=list)
    completeness_floor: float | None = Field(default=None, ge=0.0, le=1.0)
    required_fields: list[str] = Field(default_factory=list)

    if PYDANTIC_V2:

        @field_validator("phenotype", mode="before")
        @classmethod
        def _validate_phenotype(cls, value: Any) -> dict[str, Any]:
            return _normalize_phenotype(value)

        @field_validator("records_jsonl", mode="before")
        @classmethod
        def _validate_records_jsonl(cls, value: Any) -> str:
            return _normalize_records_jsonl(value)

    else:  # pragma: no cover

        @validator("phenotype", pre=True)
        def _validate_phenotype(cls, value: Any) -> dict[str, Any]:
            return _normalize_phenotype(value)

        @validator("records_jsonl", pre=True)
        def _validate_records_jsonl(cls, value: Any) -> str:
            return _normalize_records_jsonl(value)


JourneyResourceStateValue = Literal[
    "success",
    "partial",
    "empty",
    "unknown",
    "conflict",
    "unsupported",
    "denied",
    "failure",
]
JourneyResourceTypeValue = Literal[
    "artifact",
    "job",
    "fact",
    "conflict",
    "journey",
    "cohort",
    "dataset",
    "registry",
    "measure",
    "trial_review",
    "evidence",
    "current_fact",
    "journey_event",
    "mapping",
    "cohort_run",
    "dataset_manifest",
]


class JourneyResourceResponse(_StrictModel):
    """One versioned, field-filtered Journey resource."""

    resource_type: JourneyResourceTypeValue
    resource_id: str
    namespace: str
    data: dict[str, Any]
    state: JourneyResourceStateValue
    version: int = Field(ge=1)
    revision: int = Field(ge=1)
    schema_version: Literal["1.0.0"]
    compatibility_policy: Literal["same_major"]
    extensions: dict[str, Any]


class JourneyPageInfoResponse(_StrictModel):
    """Cursor metadata for one bounded Journey resource page."""

    has_next_page: bool
    end_cursor: Optional[str]
    page_size: int = Field(ge=0, le=100)
    snapshot_digest: str


class JourneyPolicyResponse(_StrictModel):
    """Complete access context and response-policy decision."""

    state: Literal["success", "denied"]
    namespace: str
    purpose: str
    role: str
    attributes: list[str]
    consent_state: Literal["active", "unknown", "withdrawn"]
    export_policy: str
    decision_id: str
    request_digest: str
    allowed_fields: list[str]
    code: Optional[str]
    policy_version: Literal["1.0.0"]


class JourneyResourcePageResponse(_StrictModel):
    """Typed response shared by versioned Journey list endpoints."""

    state: JourneyResourceStateValue
    code: Optional[str]
    resources: list[JourneyResourceResponse]
    page_info: JourneyPageInfoResponse
    policy: JourneyPolicyResponse
    schema_version: Literal["1.0.0"]
    compatibility_policy: Literal["same_major"]


class BriefRequest(_StrictModel):
    """Bounded local brief request; review configuration stays server-owned."""

    text: StrictStr = Field(min_length=1, max_length=16384, repr=False)
    model: Literal["mlx", "extractive", "maple", "maple-preview"] = "mlx"
    profile: Literal[
        "bhc",
        "brief_hospital_course",
        "clinical_handoff",
        "discharge_summary",
        "problem_oriented",
    ] = "bhc"
    review_id: Optional[str] = Field(default=None, max_length=64)


class BriefResponse(_StrictModel):
    """Protected brief response; never use this model as an access-log payload."""

    schema_version: Literal[1]
    status: Literal["needs_review", "refused"]
    summary: str = Field(repr=False)
    refusal_reason: Optional[str]
    summary_digest: str
    summary_characters: int
    digest: str
    stages: list[str]
    citations: list[dict[str, Any]]
    verdicts: list[dict[str, Any]]
    metrics: dict[str, Any]
    envelope: dict[str, Any]
    review_packet: dict[str, Any]
    provenance: dict[str, Any]
    profile_digest: Optional[str]
    backend_id: Optional[str]
    generation_contract: Optional[dict[str, Any]] = None
    claim_bindings: Optional[list[dict[str, Any]]] = None


def workflow_http_schemas() -> dict[str, dict[str, Any]]:
    """Derive bounded HTTP schemas from the existing governance wire types.

    Python parsers remain authoritative for cross-field bindings, digest
    comparisons, contiguous effect ordinals and durable custody. JSON Schema
    describes the exact fields and vocabularies; it does not grant permission.
    """
    import copy
    import re
    from dataclasses import fields

    from openmed.agent import identifiers
    from openmed.agent.action_phases import ActionPhase
    from openmed.agent.approvals import tokens
    from openmed.agent.correlation import (
        ACTION_ID_PREFIX,
        CORRELATION_TOKEN_BYTES,
        RUN_ID_PREFIX,
    )
    from openmed.agent.outcomes import (
        OUTCOME_SCHEMA_VERSION,
        OutcomeClass,
        WorkflowOutcome,
        allowed_reason_codes,
    )
    from openmed.agent.workflows.recovery import (
        CompensationLimit,
        EffectKind,
        EffectRecord,
        EffectState,
    )

    from .governed_workflows import (
        MAX_WORKFLOW_EFFECTS,
        WORKFLOW_ERROR_STATUSES,
        WORKFLOW_REQUEST_VERSION,
        WORKFLOW_RESPONSE_VERSION,
    )

    def fullmatch(pattern):
        # Python's named capture groups are not ECMA-262 JSON Schema syntax.
        pattern = re.sub(r"\(\?P<[^>]+>", "(?:", pattern)
        return {"type": "string", "pattern": "^(?:" + pattern + r")$(?![\s\S])"}

    def identifier(kind):
        grammar = identifiers._IDENTIFIER_RE.pattern.replace(
            "(?P<kind>[a-z]+):",
            kind + rf":(?=[^/]{{1,{identifiers._MAX_NAMESPACE_LENGTH}}}/)",
        )
        return {**fullmatch(grammar), "maxLength": identifiers._MAX_IDENTIFIER_LENGTH}

    def closed(properties, contract=None):
        if contract is not None and set(properties) != {
            f.name for f in fields(contract)
        }:
            raise RuntimeError("Governance wire schema drift.")
        return {
            "type": "object",
            "properties": properties,
            "required": sorted(properties),
            "additionalProperties": False,
        }

    def nullable(schema):
        return {"anyOf": [schema, {"type": "null"}]}

    digest = fullmatch(tokens._DIGEST_RE.pattern)
    reference = closed(
        {
            "schema_version": {"type": "string", "const": WORKFLOW_REQUEST_VERSION},
            "run_id": fullmatch(
                RUN_ID_PREFIX + rf"[0-9a-f]{{{CORRELATION_TOKEN_BYTES * 2}}}"
            ),
            "workflow_id": identifier("workflow"),
            "action_digest": digest,
            "expected_state_digest": nullable(digest),
            "request_id": nullable(fullmatch(r"req_[0-9a-f]{32}")),
        }
    )
    mutation = copy.deepcopy(reference)
    mutation["properties"]["expected_state_digest"] = digest
    mutation["properties"]["request_id"] = fullmatch(r"req_[0-9a-f]{32}")
    receipt = closed(
        {
            "schema_version": {
                "type": "string",
                "const": tokens.APPROVAL_RECEIPT_SCHEMA_VERSION,
            },
            "action_digest": digest,
            "token_digest": digest,
            "code": {"type": "string", "const": "approved"},
        },
        tokens.ApprovalReceipt,
    )
    review = closed({**mutation["properties"], "receipt": receipt})
    effect = closed(
        {
            "ordinal": {"type": "integer", "minimum": 0},
            "action_id": fullmatch(
                ACTION_ID_PREFIX + rf"[0-9a-f]{{{CORRELATION_TOKEN_BYTES * 2}}}"
            ),
            "tool_id": identifier("tool"),
            "kind": {"type": "string", "enum": [v.value for v in EffectKind]},
            "operation_digest": digest,
            "idempotency_key": fullmatch(r"idem_[0-9a-f]{64}"),
            "approval_required": {"type": "boolean"},
            "compensation_limit": {
                "type": "string",
                "enum": [v.value for v in CompensationLimit],
            },
            "state": {"type": "string", "enum": [v.value for v in EffectState]},
            "commit_evidence_digest": nullable(digest),
        },
        EffectRecord,
    )
    effect["oneOf"] = [
        {
            "properties": {
                "state": {"const": EffectState.PENDING.value},
                "commit_evidence_digest": {"type": "null"},
            }
        },
        {
            "properties": {
                "state": {"const": EffectState.COMMITTED.value},
                "commit_evidence_digest": digest,
            }
        },
    ]
    outcome = {
        "oneOf": [
            closed(
                {
                    "schema_version": {
                        "type": "string",
                        "const": OUTCOME_SCHEMA_VERSION,
                    },
                    "outcome_class": {"type": "string", "const": value.value},
                    "reason_code": {
                        "type": "string",
                        "enum": sorted(allowed_reason_codes(value)),
                    },
                },
                WorkflowOutcome,
            )
            for value in OutcomeClass
        ]
    }
    view = closed(
        {
            "schema_version": {"type": "string", "const": WORKFLOW_RESPONSE_VERSION},
            "run_id": reference["properties"]["run_id"],
            "workflow_id": reference["properties"]["workflow_id"],
            "action_digest": digest,
            "state_digest": digest,
            "phase": {"type": "string", "enum": [v.value for v in ActionPhase]},
            "effects": {
                "type": "array",
                "maxItems": MAX_WORKFLOW_EFFECTS,
                "items": effect,
            },
            "preview_digest": digest,
            "proposed_effect_count": {
                "type": "integer",
                "minimum": 0,
                "maximum": MAX_WORKFLOW_EFFECTS,
            },
            "committed_effect_count": {
                "type": "integer",
                "minimum": 0,
                "maximum": MAX_WORKFLOW_EFFECTS,
            },
            "outcome": nullable(outcome),
            "receipt_digest": nullable(digest),
            "cancellation_requested": {"type": "boolean"},
        }
    )
    view["allOf"] = [
        {
            "if": {"properties": {"phase": {"const": ActionPhase.COMPLETED.value}}},
            "then": {
                "properties": {
                    "effects": {
                        "items": {
                            "properties": {
                                "state": {"const": EffectState.COMMITTED.value}
                            }
                        }
                    }
                }
            },
        }
    ]
    error = closed(
        {
            "error": closed(
                {
                    "code": {"type": "string"},
                    "message": {"type": "string"},
                    "details": {
                        "anyOf": [
                            {"type": "array", "items": {}},
                            {"type": "object"},
                            {"type": "null"},
                        ]
                    },
                }
            )
        }
    )
    error["properties"]["error"]["properties"]["request_id"] = {"type": "string"}
    error["x-workflow-error-statuses"] = dict(WORKFLOW_ERROR_STATUSES)
    return {
        "reference": reference,
        "mutation": mutation,
        "review": review,
        "view": view,
        "error": error,
    }
