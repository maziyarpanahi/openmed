"""Typed sync client for the OpenMed REST service."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, Mapping, Optional

import httpx

from openmed.core.errors import LegacyRootedError
from openmed.structured.decision import (
    DecisionRequest as FixedOptionDecisionRequest,
)
from openmed.structured.decision import (
    decision_request_schema,
)
from openmed.structured.decision_interop import openai_decisions_request_schema
from openmed.utils import deprecation as _deprecation

from .governed_workflows import WorkflowReference, WorkflowView
from .journey_client_generated import (
    JourneyResourceType,
    JourneyWorkflowClientMixin,
    JourneyWorkflowName,
)
from .request_id import REQUEST_ID_HEADER, is_valid_request_id
from .workflow_client import (
    WorkflowClientError,
    WorkflowClientMixin,
    WorkflowPollPolicy,
    WorkflowReadOptions,
)

JsonDict = dict[str, Any]
KeepAliveValue = int | float | str
AggregationStrategy = Literal["simple", "first", "average", "max"]
DeidentificationMethod = Literal["mask", "remove", "replace", "hash", "shift_dates"]
PIILanguage = Literal[
    "am",
    "as",
    "bn",
    "en",
    "fr",
    "de",
    "it",
    "es",
    "nl",
    "hi",
    "gu",
    "kn",
    "ml",
    "mr",
    "ne",
    "or",
    "pl",
    "pa",
    "si",
    "ta",
    "te",
    "ur",
    "pt",
    "ar",
    "fa",
    "ja",
    "tr",
    "he",
    "id",
    "th",
    "ko",
    "ro",
    "ru",
    "sv",
    "da",
    "no",
    "sw",
    "zu",
    "xh",
    "zh",
    "uk",
    "ur",
    "cs",
    "el",
    "vi",
]

_DEFAULT_PII_MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"


@dataclass(frozen=True)
class AnalyzeRequest:
    """Typed request body for the ``POST /analyze`` endpoint."""

    text: str
    model_name: str = "disease_detection_superclinical"
    confidence_threshold: Optional[float] = 0.0
    group_entities: bool = False
    aggregation_strategy: Optional[AggregationStrategy] = "simple"
    sentence_detection: bool = True
    sentence_language: str = "en"
    sentence_clean: bool = False
    use_fast_tokenizer: bool = True
    keep_alive: Optional[KeepAliveValue] = None


@dataclass(frozen=True)
class BriefRequest:
    """Typed clinical brief request; review references are opaque handles."""

    text: str
    model: Literal["mlx", "extractive", "maple", "maple-preview"] = "mlx"
    profile: str = "bhc"
    review_id: Optional[str] = None


@dataclass(frozen=True)
class GroundRequest:
    """Typed request body for offline terminology grounding."""

    text: Optional[str] = None
    entities: Optional[list[JsonDict]] = None
    systems: tuple[str, ...] = ("rxnorm", "icd10cm", "loinc", "hpo")
    source_language: str = "en"
    top_k: int = 5
    offline: bool = True


@dataclass(frozen=True)
class ProfileRequest:
    """Typed request body for aggregate structured-record profiling."""

    records_jsonl: str
    completeness_floor: float = 0.0
    required_fields: tuple[str, ...] = ()
    athena_index: Optional[JsonDict] = None


@dataclass(frozen=True)
class ConceptAncestorRequest:
    """One caller-supplied concept hierarchy edge for cohort resolution."""

    ancestor_concept_id: int
    descendant_concept_id: int


@dataclass(frozen=True)
class CohortResolveRequest:
    """Typed request body for in-memory phenotype/cohort resolution."""

    phenotype: JsonDict
    records_jsonl: str
    concept_ancestors: tuple[ConceptAncestorRequest, ...] = ()
    completeness_floor: Optional[float] = None
    required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class PIIExtractRequest:
    """Typed request body for the ``POST /pii/extract`` endpoint."""

    text: str
    model_name: str = _DEFAULT_PII_MODEL
    confidence_threshold: float = 0.5
    use_smart_merging: bool = True
    lang: PIILanguage = "en"
    normalize_accents: Optional[bool] = None
    keep_alive: Optional[KeepAliveValue] = None


@dataclass(frozen=True)
class PIIExtractStreamRequest(PIIExtractRequest):
    """Typed request body for the ``POST /pii/extract/stream`` endpoint."""

    chunk_size: int = 1024
    window_chars: int = 4096
    tokenizer_context_chars: int = 128
    max_entity_chars: int = 512
    include_text: bool = True


@_deprecation.deprecated_parameter(
    "shift_dates",
    since="4.3",
    remove_in="5.0",
    replacement='method="shift_dates"',
    ignore_default=True,
)
@dataclass(frozen=True)
class PIIDeidentifyRequest:
    """Typed request body for the ``POST /pii/deidentify`` endpoint."""

    text: str
    method: DeidentificationMethod = "mask"
    model_name: str = _DEFAULT_PII_MODEL
    confidence_threshold: float = 0.7
    keep_year: bool = False
    shift_dates: Optional[bool] = None
    date_shift_days: Optional[int] = None
    keep_mapping: bool = False
    policy: Optional[str] = None
    use_smart_merging: bool = True
    use_safety_sweep: bool = True
    lang: PIILanguage = "en"
    normalize_accents: Optional[bool] = None
    keep_alive: Optional[KeepAliveValue] = None


@dataclass(frozen=True)
class PrivacyGatewayRequest:
    """Typed request body for the ``POST /privacy-gateway/complete`` endpoint."""

    text: str
    model_name: str = _DEFAULT_PII_MODEL
    confidence_threshold: float = 0.85
    detector_confidence_floor: float = 0.0
    policy: str = "strict"
    disallowed_entity_categories: tuple[str, ...] = ()
    use_smart_merging: bool = True
    lang: PIILanguage = "en"
    normalize_accents: Optional[bool] = None
    keep_alive: Optional[KeepAliveValue] = None


@dataclass(frozen=True)
class SystemOneRequest:
    """Named questions and protected state for the optional privacy route."""

    state: str | dict[str, Any] | list[Any]
    questions: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ModelUnloadRequest:
    """Typed request body for the ``POST /models/unload`` endpoint."""

    model_name: Optional[str] = None
    all: bool = False


@dataclass(frozen=True)
class ClientEndpoint:
    """Spec-verifiable endpoint metadata for one client method."""

    method: Literal["GET", "POST"]
    path: str
    request_fields: frozenset[str] = frozenset()


def _request_field_names(request_type: type[Any]) -> frozenset[str]:
    return frozenset(field.name for field in fields(request_type))


_WORKFLOW_REFERENCE_FIELDS = _request_field_names(WorkflowReference) | {
    "schema_version"
}


CLIENT_ENDPOINTS: Mapping[str, ClientEndpoint] = {
    "workflow_preflight": ClientEndpoint(
        "POST", "/v1/workflows/preflight", _WORKFLOW_REFERENCE_FIELDS
    ),
    "workflow_preview": ClientEndpoint(
        "POST", "/v1/workflows/preview", _WORKFLOW_REFERENCE_FIELDS
    ),
    "workflow_status": ClientEndpoint(
        "POST", "/v1/workflows/status", _WORKFLOW_REFERENCE_FIELDS
    ),
    "workflow_submit_receipt": ClientEndpoint(
        "POST",
        "/v1/workflows/review-receipts",
        _WORKFLOW_REFERENCE_FIELDS | {"receipt"},
    ),
    "workflow_cancel": ClientEndpoint(
        "POST", "/v1/workflows/cancel", _WORKFLOW_REFERENCE_FIELDS
    ),
    "brief": ClientEndpoint(
        method="POST", path="/brief", request_fields=_request_field_names(BriefRequest)
    ),
    "ground": ClientEndpoint(
        method="POST",
        path="/ground",
        request_fields=_request_field_names(GroundRequest),
    ),
    "profile": ClientEndpoint(
        method="POST",
        path="/profile",
        request_fields=_request_field_names(ProfileRequest),
    ),
    "resolve_cohort": ClientEndpoint(
        method="POST",
        path="/cohort/resolve",
        request_fields=_request_field_names(CohortResolveRequest),
    ),
    "analyze": ClientEndpoint(
        method="POST",
        path="/analyze",
        request_fields=_request_field_names(AnalyzeRequest),
    ),
    "extract_pii": ClientEndpoint(
        method="POST",
        path="/pii/extract",
        request_fields=_request_field_names(PIIExtractRequest),
    ),
    "extract_pii_stream": ClientEndpoint(
        method="POST",
        path="/pii/extract/stream",
        request_fields=_request_field_names(PIIExtractStreamRequest),
    ),
    "deidentify": ClientEndpoint(
        method="POST",
        path="/pii/deidentify",
        request_fields=_request_field_names(PIIDeidentifyRequest),
    ),
    "privacy_gateway": ClientEndpoint(
        method="POST",
        path="/privacy-gateway/complete",
        request_fields=_request_field_names(PrivacyGatewayRequest),
    ),
    "loaded_models": ClientEndpoint(method="GET", path="/models/loaded"),
    "capabilities": ClientEndpoint(method="GET", path="/v1/capabilities"),
    "journey_resources": ClientEndpoint(method="GET", path="/v1/journey/resources"),
    "system_one": ClientEndpoint(
        method="POST",
        path="/v1/systemone",
        request_fields=_request_field_names(SystemOneRequest),
    ),
    "decision": ClientEndpoint(
        method="POST",
        path="/v1/decisions",
        request_fields=frozenset(decision_request_schema()["properties"]),
    ),
    "openai_decisions": ClientEndpoint(
        method="POST",
        path="/v1/decisions",
        request_fields=frozenset(openai_decisions_request_schema()["properties"]),
    ),
    "unload_model": ClientEndpoint(
        method="POST",
        path="/models/unload",
        request_fields=_request_field_names(ModelUnloadRequest),
    ),
    "unload_all_models": ClientEndpoint(
        method="POST",
        path="/models/unload",
        request_fields=_request_field_names(ModelUnloadRequest),
    ),
}


CLIENT_OPENAPI_EXCLUSIONS: Mapping[str, str] = {
    "/health": "Deployment probe; use an operator-owned HTTP health check.",
    "/livez": "Deployment probe; use an operator-owned HTTP health check.",
    "/readyz": "Deployment probe; use an operator-owned HTTP health check.",
    "/omop/load": "Bulk loading remains an explicit direct REST operation.",
    "/pii/deidentify/stream": "De-identification streaming has no sync wrapper yet.",
    "/jobs": "Asynchronous job lifecycle has no sync wrapper yet.",
    "/jobs/{job_id}": "Asynchronous job lifecycle has no sync wrapper yet.",
    "/fhir/smart-backend/ingestions": "SMART ingestion is an operator workflow.",
    "/fhir/smart-backend/ingestions/{job_id}": "SMART ingestion is an operator workflow.",
    "/fhir/smart-backend/ingestions/{job_id}/summary": (
        "SMART ingestion is an operator workflow."
    ),
}


class OpenMedAPIError(RuntimeError, LegacyRootedError):
    """Raised when the REST service returns a non-2xx error envelope."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: Any = None,
        request_id: Optional[str] = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.request_id = request_id
        suffix = f" (request_id={request_id})" if request_id else ""
        super().__init__(f"{status_code} {code}: {message}{suffix}")


class OpenMedClient(JourneyWorkflowClientMixin, WorkflowClientMixin):
    """Small typed sync client for the OpenMed REST service.

    Non-2xx responses, including unfollowed redirects, raise
    :class:`OpenMedAPIError` for both JSON and streaming requests.
    Governed workflow operations use :class:`WorkflowClientError`, immutable
    native metadata and explicit single-attempt state changes.
    """

    def brief(
        self,
        text: str,
        *,
        model: str = "mlx",
        profile: str = "bhc",
        review_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Request a guarded local brief; returned summary is protected content."""
        return self._post(
            "/brief",
            BriefRequest(text, model, profile, review_id),
            request_id=request_id,
        )

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        timeout: Optional[float] = 30.0,
        headers: Optional[Mapping[str, str]] = None,
        request_id: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        client: Optional[httpx.Client] = None,
    ) -> None:
        if client is not None and transport is not None:
            raise ValueError("Pass either client or transport, not both.")

        self._request_id = _outgoing_request_id(request_id)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers=headers,
            transport=transport,
        )

    def __enter__(self) -> "OpenMedClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying ``httpx.Client`` if this object owns it."""
        if self._owns_client:
            self._client.close()

    def analyze(
        self,
        text: str,
        *,
        model_name: str = "disease_detection_superclinical",
        confidence_threshold: Optional[float] = 0.0,
        group_entities: bool = False,
        aggregation_strategy: Optional[AggregationStrategy] = "simple",
        sentence_detection: bool = True,
        sentence_language: str = "en",
        sentence_clean: bool = False,
        use_fast_tokenizer: bool = True,
        keep_alive: Optional[KeepAliveValue] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Analyze text with ``POST /analyze``."""
        return self._post(
            "/analyze",
            AnalyzeRequest(
                text=text,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                group_entities=group_entities,
                aggregation_strategy=aggregation_strategy,
                sentence_detection=sentence_detection,
                sentence_language=sentence_language,
                sentence_clean=sentence_clean,
                use_fast_tokenizer=use_fast_tokenizer,
                keep_alive=keep_alive,
            ),
            request_id=request_id,
        )

    def ground(
        self,
        text: Optional[str] = None,
        *,
        entities: Optional[Sequence[Mapping[str, Any]]] = None,
        systems: Sequence[str] = ("rxnorm", "icd10cm", "loinc", "hpo"),
        source_language: str = "en",
        top_k: int = 5,
        offline: bool = True,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Ground text or entity spans with ``POST /ground``; offline by default."""
        return self._post(
            "/ground",
            GroundRequest(
                text=text,
                entities=[dict(entity) for entity in entities]
                if entities is not None
                else None,
                systems=tuple(systems),
                source_language=source_language,
                top_k=top_k,
                offline=offline,
            ),
            request_id=request_id,
        )

    def profile(
        self,
        records_jsonl: str,
        *,
        completeness_floor: float = 0.0,
        required_fields: Sequence[str] = (),
        athena_index: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Profile supplied records with ``POST /profile`` without local file I/O."""
        return self._post(
            "/profile",
            ProfileRequest(
                records_jsonl=records_jsonl,
                completeness_floor=completeness_floor,
                required_fields=tuple(required_fields),
                athena_index=dict(athena_index) if athena_index is not None else None,
            ),
            request_id=request_id,
        )

    def resolve_cohort(
        self,
        phenotype: Mapping[str, Any],
        records_jsonl: str,
        *,
        concept_ancestors: Sequence[ConceptAncestorRequest] = (),
        completeness_floor: Optional[float] = None,
        required_fields: Sequence[str] = (),
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Resolve a supplied phenotype against records with ``POST /cohort/resolve``."""
        return self._post(
            "/cohort/resolve",
            CohortResolveRequest(
                phenotype=dict(phenotype),
                records_jsonl=records_jsonl,
                concept_ancestors=tuple(concept_ancestors),
                completeness_floor=completeness_floor,
                required_fields=tuple(required_fields),
            ),
            request_id=request_id,
        )

    def extract_pii(
        self,
        text: str,
        *,
        model_name: str = _DEFAULT_PII_MODEL,
        confidence_threshold: float = 0.5,
        use_smart_merging: bool = True,
        lang: PIILanguage = "en",
        normalize_accents: Optional[bool] = None,
        keep_alive: Optional[KeepAliveValue] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Extract PII entities with ``POST /pii/extract``."""
        return self._post(
            "/pii/extract",
            PIIExtractRequest(
                text=text,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                use_smart_merging=use_smart_merging,
                lang=lang,
                normalize_accents=normalize_accents,
                keep_alive=keep_alive,
            ),
            request_id=request_id,
        )

    def extract_pii_stream(
        self,
        text: str,
        *,
        model_name: str = _DEFAULT_PII_MODEL,
        confidence_threshold: float = 0.5,
        use_smart_merging: bool = True,
        lang: PIILanguage = "en",
        normalize_accents: Optional[bool] = None,
        keep_alive: Optional[KeepAliveValue] = None,
        chunk_size: int = 1024,
        window_chars: int = 4096,
        tokenizer_context_chars: int = 128,
        max_entity_chars: int = 512,
        include_text: bool = True,
        request_id: Optional[str] = None,
    ):
        """Stream PII extraction events with ``POST /pii/extract/stream``."""
        yield from self._post_lines(
            "/pii/extract/stream",
            PIIExtractStreamRequest(
                text=text,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                use_smart_merging=use_smart_merging,
                lang=lang,
                normalize_accents=normalize_accents,
                keep_alive=keep_alive,
                chunk_size=chunk_size,
                window_chars=window_chars,
                tokenizer_context_chars=tokenizer_context_chars,
                max_entity_chars=max_entity_chars,
                include_text=include_text,
            ),
            request_id=request_id,
        )

    @_deprecation.deprecated_parameter(
        "shift_dates",
        since="4.3",
        remove_in="5.0",
        replacement='method="shift_dates"',
    )
    def deidentify(
        self,
        text: str,
        *,
        method: DeidentificationMethod = "mask",
        model_name: str = _DEFAULT_PII_MODEL,
        confidence_threshold: float = 0.7,
        keep_year: bool = False,
        shift_dates: Optional[bool] = None,
        date_shift_days: Optional[int] = None,
        keep_mapping: bool = False,
        policy: Optional[str] = None,
        use_smart_merging: bool = True,
        use_safety_sweep: bool = True,
        lang: PIILanguage = "en",
        normalize_accents: Optional[bool] = None,
        keep_alive: Optional[KeepAliveValue] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """De-identify text with ``POST /pii/deidentify``."""
        return self._post(
            "/pii/deidentify",
            PIIDeidentifyRequest(
                text=text,
                method=method,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                keep_year=keep_year,
                shift_dates=shift_dates,
                date_shift_days=date_shift_days,
                keep_mapping=keep_mapping,
                policy=policy,
                use_smart_merging=use_smart_merging,
                use_safety_sweep=use_safety_sweep,
                lang=lang,
                normalize_accents=normalize_accents,
                keep_alive=keep_alive,
            ),
            request_id=request_id,
        )

    def privacy_gateway(
        self,
        text: str,
        *,
        model_name: str = _DEFAULT_PII_MODEL,
        confidence_threshold: float = 0.85,
        detector_confidence_floor: float = 0.0,
        policy: str = "strict",
        disallowed_entity_categories: tuple[str, ...] = (),
        use_smart_merging: bool = True,
        lang: PIILanguage = "en",
        normalize_accents: Optional[bool] = None,
        keep_alive: Optional[KeepAliveValue] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Complete a redacted external LLM round-trip."""
        return self._post(
            "/privacy-gateway/complete",
            PrivacyGatewayRequest(
                text=text,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                detector_confidence_floor=detector_confidence_floor,
                policy=policy,
                disallowed_entity_categories=disallowed_entity_categories,
                use_smart_merging=use_smart_merging,
                lang=lang,
                normalize_accents=normalize_accents,
                keep_alive=keep_alive,
            ),
            request_id=request_id,
        )

    def loaded_models(self, *, request_id: Optional[str] = None) -> JsonDict:
        """Return loaded model and warm-pool state."""
        return self._request("GET", "/models/loaded", request_id=request_id)

    def capabilities(self, *, request_id: Optional[str] = None) -> JsonDict:
        """Return the server's value-free capability descriptor and digest."""
        return self._request("GET", "/v1/capabilities", request_id=request_id)

    def journey_resources(
        self,
        resource_type: JourneyResourceType,
        *,
        namespace: str = "default",
        purpose: str = "care_review",
        role: str = "clinician",
        attributes: Sequence[str] = (),
        consent_state: str = "active",
        export_policy: str = "metadata_only",
        first: int = 20,
        after: Optional[str] = None,
        fields: Sequence[str] = (),
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """List a bounded page from ``GET /v1/journey/resources``."""

        params: dict[str, Any] = {
            "first": first,
            "namespace": namespace,
            "purpose": purpose,
            "role": role,
            "consent_state": consent_state,
            "export_policy": export_policy,
            "resource_type": resource_type,
        }
        if attributes:
            params["attributes"] = ",".join(attributes)
        if after is not None:
            params["after"] = after
        if fields:
            params["fields"] = ",".join(fields)
        return self._request(
            "GET",
            "/v1/journey/resources",
            params=params,
            request_id=request_id,
        )

    def decision(
        self,
        request: FixedOptionDecisionRequest | Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Evaluate a calibrated fixed-option decision with ``POST /v1/decisions``."""

        payload = request.to_dict() if hasattr(request, "to_dict") else dict(request)
        return self._request(
            "POST",
            "/v1/decisions",
            json=payload,
            request_id=request_id,
        )

    def openai_decisions(
        self,
        request: Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Send an OpenAI-compatible Decisions body to ``POST /v1/decisions``.

        The service answers in the same shape: ``model``, one entry per
        question under ``answers``, an ``openmed`` object carrying the
        review requirement, advisory, calibration and backend provenance, and
        a value-free policy ``receipt``.

        Args:
            request: ``{"model": str, "input": str, "questions": [question]}``;
                ``model`` must name the model the service decides with.
            request_id: Optional correlation identifier for this call.

        Returns:
            The OpenAI-compatible Decisions response.

        Raises:
            OpenMedAPIError: If the service refuses the body, for example with
                ``decision_request_ambiguous`` or ``model_not_served``.
        """

        return self._request(
            "POST",
            "/v1/decisions",
            json=dict(request),
            request_id=request_id,
        )

    def system_one(
        self, request: SystemOneRequest, *, request_id: Optional[str] = None
    ) -> JsonDict:
        """Send a System One body through the local de-identification route."""
        return self._post("/v1/systemone", request, request_id=request_id)

    def unload_model(
        self,
        model_name: str,
        *,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """Unload one inactive model from the service."""
        return self._post(
            "/models/unload",
            ModelUnloadRequest(model_name=model_name),
            request_id=request_id,
        )

    def unload_all_models(self, *, request_id: Optional[str] = None) -> JsonDict:
        """Unload every inactive model from the service."""
        return self._post(
            "/models/unload",
            ModelUnloadRequest(all=True),
            request_id=request_id,
        )

    def _post(
        self,
        path: str,
        payload: object,
        *,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        return self._request(
            "POST",
            path,
            json=asdict(payload),
            request_id=request_id,
        )

    def _post_lines(
        self,
        path: str,
        payload: object,
        *,
        request_id: Optional[str] = None,
    ):
        active_request_id = _outgoing_request_id(request_id) or self._request_id
        headers = {"Accept": "application/x-ndjson"}
        if active_request_id:
            headers[REQUEST_ID_HEADER] = active_request_id
        with self._client.stream(
            "POST",
            path,
            json=asdict(payload),
            headers=headers,
        ) as response:
            if not response.is_success:
                response.read()
                self._raise_api_error(response, request_id=active_request_id)
            for line in response.iter_lines():
                if line:
                    yield json.loads(line)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Optional[JsonDict] = None,
        params: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        active_request_id = _outgoing_request_id(request_id) or self._request_id
        headers = {REQUEST_ID_HEADER: active_request_id} if active_request_id else None
        response = self._client.request(
            method,
            path,
            json=json,
            params=params,
            headers=headers,
        )
        if not response.is_success:
            self._raise_api_error(response, request_id=active_request_id)

        payload = response.json()
        if not isinstance(payload, dict):
            raise OpenMedAPIError(
                status_code=response.status_code,
                code="invalid_response",
                message="Expected JSON object response from OpenMed REST service",
                details=payload,
                request_id=_response_request_id(response, active_request_id),
            )
        return payload

    def _raise_api_error(
        self,
        response: httpx.Response,
        *,
        request_id: Optional[str],
    ) -> None:
        code = "http_error"
        message = response.reason_phrase or "HTTP error"
        details: Any = None

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            error = payload["error"]
            code = str(error.get("code") or code)
            message = str(error.get("message") or message)
            details = error.get("details")

        raise OpenMedAPIError(
            status_code=response.status_code,
            code=code,
            message=message,
            details=details,
            request_id=_response_request_id(response, request_id),
        )


def _outgoing_request_id(request_id: Optional[str]) -> Optional[str]:
    """Return a conforming outgoing request id, or ``None`` when unset."""
    if not request_id:
        return None
    if not is_valid_request_id(request_id):
        # Never echo the rejected value; it may carry identifiers.
        raise ValueError(
            "request_id must be 1-128 ASCII letters, digits, '_', '.', ':' or '-'."
        )
    return request_id


def _response_request_id(
    response: httpx.Response,
    fallback: Optional[str],
) -> Optional[str]:
    """Return the response correlation id only when it conforms."""
    candidate = response.headers.get(REQUEST_ID_HEADER)
    return candidate if is_valid_request_id(candidate) else fallback


__all__ = [
    "AnalyzeRequest",
    "CLIENT_ENDPOINTS",
    "CLIENT_OPENAPI_EXCLUSIONS",
    "ClientEndpoint",
    "CohortResolveRequest",
    "ConceptAncestorRequest",
    "FixedOptionDecisionRequest",
    "GroundRequest",
    "JourneyResourceType",
    "JourneyWorkflowClientMixin",
    "JourneyWorkflowName",
    "ModelUnloadRequest",
    "OpenMedAPIError",
    "OpenMedClient",
    "PIIDeidentifyRequest",
    "PIIExtractRequest",
    "PIIExtractStreamRequest",
    "ProfileRequest",
    "WorkflowClientError",
    "WorkflowPollPolicy",
    "WorkflowReadOptions",
    "WorkflowReference",
    "WorkflowView",
]
