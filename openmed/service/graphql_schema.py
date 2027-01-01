"""Typed GraphQL schema for the OpenMed service."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any, Optional, cast

import strawberry
from graphql import GraphQLError, ValidationRule
from strawberry.extensions import SchemaExtension
from strawberry.fastapi import BaseContext
from strawberry.scalars import JSON
from strawberry.types import Info

from openmed.core.capabilities import capability_descriptor
from openmed.core.labels import CANONICAL_LABELS, policy_label_for
from openmed.core.policy import PolicyProfile, load_policy
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.span import parse_span_evidence
from openmed.risk import risk_report
from openmed.utils import deprecation as _deprecation

from .admission import (
    AUTH_SCOPE_KEY,
    TRANSPORT_GRAPHQL,
    AdmissionController,
    AdmissionRejected,
    AdmissionSaturated,
    release_when_settled,
)
from .auth import AuthPrincipal, scopes_satisfy
from .drain import SHUTTING_DOWN, SHUTTING_DOWN_MESSAGE, ServiceShuttingDownError
from .graphql_limits import GraphQLLimitsExtension
from .graphql_span_fields import CANONICAL_SPAN_FIELDS
from .journey_access import JourneyAccessGate, JourneyAccessRequest
from .journey_resources import (
    JourneyAccessPolicy,
    JourneyResourceCatalog,
    JourneyResourceKind,
    JourneyResourcePage,
    parse_access_attributes,
    parse_resource_fields,
)
from .runtime import ModelNotServedError, ServiceRuntime
from .schemas import AnalyzeRequest, PIIDeidentifyRequest

_DEFAULT_PII_MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
SAFE_RESOLVER_ERROR = "The OpenMed GraphQL operation could not be completed."
GRAPHQL_FIELD_SCOPES = {
    "analyze": ("analyze:write",),
    "deidentify": ("pii:write",),
    "journeyResources": ("journey:read",),
    "entityTypes": (),
    # Same read scope as REST GET /v1/capabilities and GET /models/loaded.
    "capabilities": ("models:read",),
}
# Root fields that start model or heavy work, mirroring the REST route
# policies of ``/analyze``, ``/pii/deidentify`` and ``/v1/journey/resources``.
GRAPHQL_ADMITTED_FIELDS = frozenset({"analyze", "deidentify", "journeyResources"})
ADMISSION_REJECTED_CODE = "OPENMED_ADMISSION_REJECTED"
ADMISSION_REJECTED_MESSAGE = "Request admission limit reached; retry later."


class FieldScopeExtension(SchemaExtension):
    """Authorize the complete GraphQL document before any resolver executes."""

    def on_validate(self):
        context = self.execution_context.context
        request = getattr(context, "request", None)
        auth = getattr(
            getattr(getattr(request, "app", None), "state", None), "auth", None
        )
        if auth is not None and auth.enabled:
            principal = request.scope.get("openmed.auth")
            granted = principal.scopes if isinstance(principal, AuthPrincipal) else ()

            class FieldScopeRule(ValidationRule):
                def enter_field(self, node, *_):
                    parent = self.context.get_parent_type()
                    if parent is not None and parent.name == "Query":
                        required = GRAPHQL_FIELD_SCOPES.get(node.name.value)
                        if node.name.value in {"__schema", "__type", "__typename"}:
                            required = ()
                        if required is None or not scopes_satisfy(granted, required):
                            self.report_error(
                                GraphQLError(
                                    "Operation is not permitted.",
                                    extensions={"code": "OPENMED_FORBIDDEN"},
                                )
                            )

            self.execution_context.validation_rules += (FieldScopeRule,)
        yield


class RequestAdmissionExtension(SchemaExtension):
    """Admit each model-backed root field through the shared controller.

    Every selected ``analyze``, ``deidentify`` or ``journeyResources`` field,
    aliases included, takes one permit from the same principal budget that
    REST requests use, so batching fields into one document cannot exceed a
    principal's share. A rejected field fails with a value-free
    ``OPENMED_ADMISSION_REJECTED`` error, and the HTTP response carries the
    matching 429 or 503 status and ``Retry-After`` header.
    """

    def resolve(
        self,
        _next: Callable[..., Any],
        root: Any,
        info: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Wrap admitted root fields; pass every other field through."""
        if (
            info.field_name not in GRAPHQL_ADMITTED_FIELDS
            or info.parent_type.name != "Query"
        ):
            return _next(root, info, *args, **kwargs)
        controller = getattr(
            getattr(info.context, "runtime", None), "admission_controller", None
        )
        if not isinstance(controller, AdmissionController) or not controller.enabled:
            return _next(root, info, *args, **kwargs)
        return self._admitted(controller, _next, root, info, args, kwargs)

    async def _admitted(
        self,
        controller: AdmissionController,
        _next: Callable[..., Any],
        root: Any,
        info: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        request = getattr(info.context, "request", None)
        scope = getattr(request, "scope", None)
        principal = scope.get(AUTH_SCOPE_KEY) if isinstance(scope, Mapping) else None
        try:
            permit = await controller.acquire(
                controller.ticket(principal, transport=TRANSPORT_GRAPHQL)
            )
        except AdmissionRejected as exc:
            _mark_admission_rejection(info.context, exc)
            raise GraphQLError(
                ADMISSION_REJECTED_MESSAGE,
                extensions={"code": ADMISSION_REJECTED_CODE, "reason": exc.reason},
            ) from None
        settled = False
        try:
            result = _next(root, info, *args, **kwargs)
            if inspect.isawaitable(result):
                result = await result
            settled = True
            return result
        finally:
            if settled:
                permit.release()
            else:
                # A failed or timed-out resolver may leave model work running;
                # keep the unit until the request's tracked work settles.
                release_when_settled(permit)


def _mark_admission_rejection(context: Any, exc: AdmissionRejected) -> None:
    response = getattr(context, "response", None)
    if response is None:
        return
    # A saturated service (503) outranks a principal over its share (429).
    if response.status_code != AdmissionSaturated.status_code:
        response.status_code = exc.status_code
    response.headers["Retry-After"] = exc.retry_after_header


class OpenMedGraphQLContext(BaseContext):
    """Request context carrying the service's shared runtime."""

    def __init__(
        self,
        runtime: ServiceRuntime,
        journey_resources: JourneyResourceCatalog,
        journey_access_policy: JourneyAccessPolicy,
        *,
        journey_access: JourneyAccessGate | None = None,
        principal: AuthPrincipal | None = None,
    ) -> None:
        """Bind shared service state and the authenticated caller.

        Args:
            runtime: Shared service runtime.
            journey_resources: Shared Journey catalog.
            journey_access_policy: Active Journey policy envelope.
            journey_access: Shared Journey access gate; built from the
                environment when omitted.
            principal: Authenticated principal from the transport, if any.
        """
        self.runtime = runtime
        self.journey_resources = journey_resources
        self.journey_access_policy = journey_access_policy
        self.journey_access = (
            JourneyAccessGate.from_env() if journey_access is None else journey_access
        )
        self.principal = principal if type(principal) is AuthPrincipal else None


@strawberry.enum(name="JourneyResourceKind")
class JourneyResourceKindType(Enum):
    """Resource families available through the Journey read contract."""

    ARTIFACT = "artifact"
    JOB = "job"
    FACT = "fact"
    CONFLICT = "conflict"
    JOURNEY = "journey"
    COHORT = "cohort"
    DATASET = "dataset"
    REGISTRY = "registry"
    MEASURE = "measure"
    TRIAL_REVIEW = "trial_review"
    EVIDENCE = "evidence"
    CURRENT_FACT = "current_fact"
    JOURNEY_EVENT = "journey_event"
    MAPPING = "mapping"
    COHORT_RUN = "cohort_run"
    DATASET_MANIFEST = "dataset_manifest"


@strawberry.type
class JourneyResource:
    """One versioned, field-filtered Journey resource."""

    resource_type: str
    resource_id: str
    namespace: str
    data: JSON
    state: str
    version: int
    revision: int
    schema_version: str
    compatibility_policy: str
    extensions: JSON


@strawberry.type
class JourneyPageInfo:
    """Bounded cursor metadata for a Journey resource connection."""

    has_next_page: bool
    end_cursor: Optional[str]
    page_size: int
    snapshot_digest: str


@strawberry.type
class JourneyPolicyMetadata:
    """Inspectible access context and minimum-necessary field policy."""

    state: str
    namespace: str
    purpose: str
    role: str
    attributes: list[str]
    consent_state: str
    export_policy: str
    decision_id: str
    request_digest: str
    allowed_fields: list[str]
    code: Optional[str]
    policy_version: str


@strawberry.type
class JourneyResourceConnection:
    """Typed Journey list response that preserves non-success states."""

    state: str
    code: Optional[str]
    resources: list[JourneyResource]
    page_info: JourneyPageInfo
    policy: JourneyPolicyMetadata
    schema_version: str
    compatibility_policy: str

    @classmethod
    def from_page(cls, page: JourneyResourcePage) -> "JourneyResourceConnection":
        """Build a GraphQL connection from the shared Python page contract."""

        resources = [
            JourneyResource(
                resource_type=str(item["resource_type"]),
                resource_id=str(item["resource_id"]),
                namespace=str(item["namespace"]),
                data=cast(JSON, dict(item["data"])),
                state=str(item["state"]),
                version=int(item["version"]),
                revision=int(item["revision"]),
                schema_version=str(item["schema_version"]),
                compatibility_policy=str(item["compatibility_policy"]),
                extensions=cast(JSON, dict(item["extensions"])),
            )
            for item in page.resources
        ]
        return cls(
            state=page.state.value,
            code=page.code,
            resources=resources,
            page_info=JourneyPageInfo(
                has_next_page=page.page_info.has_next_page,
                end_cursor=page.page_info.end_cursor,
                page_size=page.page_info.page_size,
                snapshot_digest=page.page_info.snapshot_digest,
            ),
            policy=JourneyPolicyMetadata(
                state=page.policy.state.value,
                namespace=page.policy.namespace,
                purpose=page.policy.purpose,
                role=page.policy.role,
                attributes=list(page.policy.attributes),
                consent_state=page.policy.consent_state,
                export_policy=page.policy.export_policy,
                decision_id=page.policy.decision_id,
                request_digest=page.policy.request_digest,
                allowed_fields=list(page.policy.allowed_fields),
                code=page.policy.code,
                policy_version=page.policy.policy_version,
            ),
            schema_version=page.schema_version,
            compatibility_policy=page.compatibility_policy,
        )


@strawberry.input
class AnalyzeInput:
    """Inputs accepted by the ``analyze`` query."""

    text: str
    model_name: str = "disease_detection_superclinical"
    confidence_threshold: Optional[float] = 0.0
    group_entities: bool = False
    aggregation_strategy: Optional[str] = "simple"
    sentence_detection: bool = True
    sentence_language: str = "en"
    sentence_clean: bool = False
    use_fast_tokenizer: bool = True
    keep_alive: Optional[JSON] = None

    def to_request(self) -> AnalyzeRequest:
        """Validate and convert this input to the REST pipeline contract."""
        return AnalyzeRequest(
            text=self.text,
            model_name=self.model_name,
            confidence_threshold=self.confidence_threshold,
            group_entities=self.group_entities,
            aggregation_strategy=self.aggregation_strategy,
            sentence_detection=self.sentence_detection,
            sentence_language=self.sentence_language,
            sentence_clean=self.sentence_clean,
            use_fast_tokenizer=self.use_fast_tokenizer,
            keep_alive=self.keep_alive,
        )


@_deprecation.deprecated_parameter(
    "shift_dates",
    since="4.3",
    remove_in="5.0",
    replacement='method="shift_dates"',
    ignore_default=True,
)
@strawberry.input
class DeidentifyInput:
    """Inputs accepted by the ``deidentify`` query."""

    text: str
    method: str = "mask"
    model_name: str = _DEFAULT_PII_MODEL
    confidence_threshold: float = 0.7
    keep_year: bool = False
    shift_dates: Optional[bool] = None
    date_shift_days: Optional[int] = None
    keep_mapping: bool = False
    policy: Optional[str] = None
    use_smart_merging: bool = True
    use_safety_sweep: bool = True
    lang: str = "en"
    normalize_accents: Optional[bool] = None
    keep_alive: Optional[JSON] = None

    def to_request(self) -> PIIDeidentifyRequest:
        """Validate and convert this input to the REST pipeline contract."""
        return PIIDeidentifyRequest(
            text=self.text,
            method=self.method,
            model_name=self.model_name,
            confidence_threshold=self.confidence_threshold,
            keep_year=self.keep_year,
            shift_dates=self.shift_dates,
            date_shift_days=self.date_shift_days,
            keep_mapping=self.keep_mapping,
            policy=self.policy,
            use_smart_merging=self.use_smart_merging,
            use_safety_sweep=self.use_safety_sweep,
            lang=self.lang,
            normalize_accents=self.normalize_accents,
            keep_alive=self.keep_alive,
        )


@strawberry.type
class Entity:
    """A model-produced entity with source offsets."""

    text: str
    label: str
    confidence: float
    start: Optional[int]
    end: Optional[int]
    metadata: JSON

    @classmethod
    def from_mapping(cls, item: Mapping[str, Any]) -> Entity:
        """Build a typed entity from a service payload."""
        return cls(
            text=str(item.get("text") or ""),
            label=str(item.get("label") or item.get("entity_type") or "UNKNOWN"),
            confidence=_float(item.get("confidence")),
            start=_optional_int(item.get("start")),
            end=_optional_int(item.get("end")),
            metadata=_json_mapping(item.get("metadata")),
        )


SPAN_LABEL_DEPRECATION = (
    "Use canonicalLabel. label is kept for compatibility; removing it is a 5.0 "
    "decision."
)
SPAN_TEXT_DEPRECATION = (
    "Use textHash. text can carry the raw span surface and is kept for "
    "compatibility; removing it is a 5.0 decision."
)
# Entity mappings name two canonical span fields differently.
_SPAN_FIELD_FALLBACKS = {"score": "confidence", "replacement": "redacted_text"}


def _span_field_value(kind: str, value: Any) -> Any:
    """Convert one mapping value to its generated GraphQL field type."""
    if kind.startswith("["):
        item_kind = kind[1:-3]  # "[String!]!" -> "String"
        return [_span_item_value(item_kind, item) for item in value or ()]
    if kind == "JSON!":
        return _json_mapping(value)
    if kind == "Int":
        return _optional_int(value)
    if kind == "Float":
        return _optional_float(value)
    if kind == "Boolean":
        return None if value is None else bool(value)
    return _optional_str(value)


def _span_item_value(kind: str, value: Any) -> Any:
    """Convert one non-null list item to its generated GraphQL type."""
    if kind == "EvidenceRef":
        return EvidenceRefType.from_ref(value)
    if kind == "JSON":
        return _json_mapping(value)
    if kind == "Int":
        return int(value)
    if kind == "Float":
        return float(value)
    if kind == "Boolean":
        return bool(value)
    return str(value)


def _span_evidence(value: Any, *, from_entity: bool) -> tuple[EvidenceRef, ...]:
    """Return the typed locators of a span's ``evidence``.

    An entity mapping keeps its audit evidence (raw label, language, model id)
    under ``evidence`` as a mapping; that is not a locator list, so a span
    view built from an entity carries no locators. Canonical spans must hold a
    list of ``EvidenceRef``; anything else fails closed.
    """
    if from_entity and (value is None or isinstance(value, Mapping)):
        return ()
    return parse_span_evidence(value)


@strawberry.type(name="EvidenceLocation")
class EvidenceLocationType:
    """Unicode scalar offsets of a ``text_span`` locator; ``end`` > ``start``."""

    start: int
    end: int


@strawberry.type(name="EvidenceRef")
class EvidenceRefType:
    """One value-free span evidence locator (platform contract item E1).

    Locators carry offsets and digests, never text. ``kind`` is ``digest``
    (a whole artifact) or ``text_span`` (a ``[start, end)`` range, with
    ``location`` set).
    """

    schema_version: int
    kind: str
    evidence_type: str
    digest: str
    media_type: Optional[str]
    evidence_schema: Optional[str]
    locator: Optional[str]
    location: Optional[EvidenceLocationType]

    @classmethod
    def from_ref(cls, ref: EvidenceRef) -> EvidenceRefType:
        """Build the GraphQL view of one ``EvidenceRef``."""
        location = ref.location
        return cls(
            schema_version=ref.schema_version,
            kind=ref.kind,
            evidence_type=ref.evidence_type,
            digest=ref.digest,
            media_type=ref.media_type,
            evidence_schema=ref.evidence_schema,
            locator=ref.locator,
            location=(
                None
                if location is None
                else EvidenceLocationType(
                    start=int(location["start"]), end=int(location["end"])
                )
            ),
        )


@strawberry.type(name="OpenMedSpan")
class OpenMedSpanType:
    """Canonical OpenMed span fields exposed for selective retrieval."""

    label: str = strawberry.field(deprecation_reason=SPAN_LABEL_DEPRECATION)
    text: Optional[str] = strawberry.field(deprecation_reason=SPAN_TEXT_DEPRECATION)
    # BEGIN generated canonical span annotations
    schema_version: Optional[int]
    doc_id: Optional[str]
    start: Optional[int]
    end: Optional[int]
    text_hash: Optional[str]
    entity_type: Optional[str]
    canonical_label: Optional[str]
    policy_label: Optional[str]
    regulatory_tags: list[str]
    score: Optional[float]
    detector: Optional[str]
    evidence: list[EvidenceRefType]
    action: Optional[str]
    replacement: Optional[str]
    reversible_id: Optional[str]
    section: Optional[str]
    metadata: JSON
    # END generated canonical span annotations

    @classmethod
    def from_mapping(
        cls, item: Mapping[str, Any], *, from_entity: bool = False
    ) -> OpenMedSpanType:
        """Build a canonical span view from a span or entity mapping.

        Args:
            item: A canonical span mapping, or an entity mapping when the
                result has no canonical spans.
            from_entity: ``item`` is an entity mapping, whose ``evidence`` is
                an audit record rather than span locators.
        """
        values: dict[str, Any] = {}
        for name, kind in CANONICAL_SPAN_FIELDS:
            fallback = _SPAN_FIELD_FALLBACKS.get(name)
            raw = item.get(name)
            if fallback is not None:
                raw = item.get(name, item.get(fallback))
            if name == "evidence":
                raw = _span_evidence(raw, from_entity=from_entity)
            values[name] = _span_field_value(kind, raw)
        label = (
            item.get("label")
            or values.get("canonical_label")
            or values.get("entity_type")
            or "UNKNOWN"
        )
        return cls(label=str(label), text=_optional_str(item.get("text")), **values)


@strawberry.type
class PolicyAction:
    """One label-to-action entry from a policy profile."""

    label: str
    action: str


@strawberry.type(name="PolicyProfile")
class PolicyProfileType:
    """Selected de-identification policy details."""

    name: str
    schema_version: int
    posture: str
    threshold_profile: str
    default_action: str
    default_action_bias: str
    arbitration_mode: str
    strict_no_leak: bool
    safety_sweep_mandatory: bool
    keep_mapping: bool
    reversible_id: bool
    forced_cascade_tiers: list[str]
    actions: list[PolicyAction]
    policy_label_actions: list[PolicyAction]
    metadata: JSON

    @classmethod
    def from_profile(cls, profile: PolicyProfile) -> PolicyProfileType:
        """Build a field-selectable policy profile."""
        return cls(
            name=profile.name,
            schema_version=profile.schema_version,
            posture=profile.posture,
            threshold_profile=profile.threshold_profile,
            default_action=profile.default_action,
            default_action_bias=profile.default_action_bias,
            arbitration_mode=profile.arbitration_mode,
            strict_no_leak=profile.strict_no_leak,
            safety_sweep_mandatory=profile.safety_sweep_mandatory,
            keep_mapping=profile.keep_mapping,
            reversible_id=profile.reversible_id,
            forced_cascade_tiers=list(profile.forced_cascade_tiers),
            actions=[
                PolicyAction(label=label, action=action)
                for label, action in sorted(profile.actions.items())
            ],
            policy_label_actions=[
                PolicyAction(label=label, action=action)
                for label, action in sorted(profile.policy_label_actions.items())
            ],
            metadata=dict(profile.metadata),
        )


@strawberry.type
class RiskFacets:
    """Aggregate residual-risk facets without source identifier values."""

    leakage_rate: float
    reidentification_rate: float
    minimum_k: int
    singleton_record_count: int
    quasi_identifier_count: int

    @classmethod
    def from_result(cls, result: Mapping[str, Any]) -> RiskFacets:
        """Compute safe aggregate risk facets for a de-identification result."""
        report = risk_report(
            str(result.get("deidentified_text") or ""),
            original=str(result.get("original_text") or ""),
        )
        return cls(
            leakage_rate=_float(report.get("leakage_rate")),
            reidentification_rate=_float(report.get("reid_rate")),
            minimum_k=int(report.get("k_min") or 0),
            singleton_record_count=len(report.get("singleton_records") or ()),
            quasi_identifier_count=len(report.get("quasi_identifiers") or ()),
        )


@strawberry.type
class EntityType:
    """A canonical entity label and its policy category."""

    label: str
    policy_label: str


@strawberry.type
class CapabilityBackend:
    """Whether one optional backend is installed."""

    name: str
    extra: str
    available: bool


@strawberry.type
class CapabilitySurface:
    """Whether the packages one OpenMed surface needs are installed."""

    name: str
    available: bool


@strawberry.type
class CapabilitySchemaVersion:
    """The version of one canonical record schema."""

    name: str
    version: int


@strawberry.type
class Capabilities:
    """The canonical, value-free capability descriptor of this server.

    Field values come unchanged from the Python capability descriptor, so
    ``digest`` equals the digest REST and the Python API report for the same
    runtime. It never carries hostnames, paths or environment values.
    """

    schema: str
    schema_version: int
    backends: list[CapabilityBackend]
    surfaces: list[CapabilitySurface]
    served_models: list[str]
    schema_versions: list[CapabilitySchemaVersion]
    policy_profiles: list[str]
    digest: str

    @classmethod
    def from_descriptor(cls, descriptor: Mapping[str, Any]) -> Capabilities:
        """Project a capability descriptor onto the typed GraphQL object."""
        return cls(
            schema=str(descriptor["schema"]),
            schema_version=int(descriptor["schema_version"]),
            backends=[
                CapabilityBackend(
                    name=str(item["name"]),
                    extra=str(item["extra"]),
                    available=bool(item["available"]),
                )
                for item in descriptor["backends"]
            ],
            surfaces=[
                CapabilitySurface(
                    name=str(item["name"]), available=bool(item["available"])
                )
                for item in descriptor["surfaces"]
            ],
            served_models=[str(item) for item in descriptor["served_models"]],
            schema_versions=[
                CapabilitySchemaVersion(
                    name=str(item["name"]), version=int(item["version"])
                )
                for item in descriptor["schema_versions"]
            ],
            policy_profiles=[str(item) for item in descriptor["policy_profiles"]],
            digest=str(descriptor["digest"]),
        )


def _span_views(
    result: Mapping[str, Any], entity_items: Sequence[Mapping[str, Any]]
) -> list[OpenMedSpanType]:
    """Return span views from canonical spans, else from the entities."""
    span_items = _mapping_items(result.get("spans"))
    if span_items:
        return [OpenMedSpanType.from_mapping(item) for item in span_items]
    return [
        OpenMedSpanType.from_mapping(item, from_entity=True) for item in entity_items
    ]


@strawberry.type
class AnalyzePayload:
    """Typed result returned by the ``analyze`` query."""

    text: str
    entities: list[Entity]
    spans: list[OpenMedSpanType]
    model_name: str
    timestamp: str
    processing_time: Optional[float]
    metadata: JSON

    @classmethod
    def from_mapping(cls, result: Mapping[str, Any]) -> AnalyzePayload:
        """Build a typed analysis response from the service payload."""
        entity_items = _mapping_items(result.get("entities"))
        return cls(
            text=str(result.get("text") or ""),
            entities=[Entity.from_mapping(item) for item in entity_items],
            spans=_span_views(result, entity_items),
            model_name=str(result.get("model_name") or ""),
            timestamp=str(result.get("timestamp") or ""),
            processing_time=_optional_float(result.get("processing_time")),
            metadata=_json_mapping(result.get("metadata")),
        )


@strawberry.type
class DeidentifyPayload:
    """Typed result returned by the ``deidentify`` query."""

    original_text: str
    deidentified_text: str
    entities: list[Entity]
    spans: list[OpenMedSpanType]
    method: str
    timestamp: str
    num_entities_redacted: int
    metadata: JSON
    mapping: Optional[JSON]
    policy: Optional[PolicyProfileType]
    risk: RiskFacets

    @classmethod
    def from_mapping(
        cls,
        result: Mapping[str, Any],
        *,
        policy_name: Optional[str],
    ) -> DeidentifyPayload:
        """Build a typed de-identification response from the service payload."""
        entity_items = _mapping_items(result.get("pii_entities"))
        mapping = result.get("mapping")
        return cls(
            original_text=str(result.get("original_text") or ""),
            deidentified_text=str(result.get("deidentified_text") or ""),
            entities=[Entity.from_mapping(item) for item in entity_items],
            spans=_span_views(result, entity_items),
            method=str(result.get("method") or ""),
            timestamp=str(result.get("timestamp") or ""),
            num_entities_redacted=int(result.get("num_entities_redacted") or 0),
            metadata=_json_mapping(result.get("metadata")),
            mapping=dict(mapping) if isinstance(mapping, Mapping) else None,
            policy=(
                PolicyProfileType.from_profile(load_policy(policy_name))
                if policy_name is not None
                else None
            ),
            risk=RiskFacets.from_result(result),
        )


@strawberry.type
class Query:
    """Read-only OpenMed GraphQL operations."""

    @strawberry.field
    async def analyze(
        self,
        info: Info[OpenMedGraphQLContext, None],
        input: AnalyzeInput,
    ) -> AnalyzePayload:
        """Analyze text with the shared service runtime and warm pool."""
        try:
            payload = input.to_request()
            result = await _run_analyze(info.context.runtime, payload)
            return AnalyzePayload.from_mapping(result)
        except ModelNotServedError:
            raise GraphQLError(
                "Requested model is not served", extensions={"code": "model_not_served"}
            ) from None
        except ServiceShuttingDownError:
            raise GraphQLError(
                SHUTTING_DOWN_MESSAGE, extensions={"code": SHUTTING_DOWN}
            ) from None
        except Exception:
            raise GraphQLError(
                SAFE_RESOLVER_ERROR,
                extensions={"code": "OPENMED_RESOLVER_ERROR"},
            ) from None

    @strawberry.field
    async def deidentify(
        self,
        info: Info[OpenMedGraphQLContext, None],
        input: DeidentifyInput,
    ) -> DeidentifyPayload:
        """De-identify text with the shared service runtime and warm pool."""
        try:
            payload = input.to_request()
            result = await _run_deidentify(info.context.runtime, payload)
            return DeidentifyPayload.from_mapping(result, policy_name=payload.policy)
        except ModelNotServedError:
            raise GraphQLError(
                "Requested model is not served", extensions={"code": "model_not_served"}
            ) from None
        except ServiceShuttingDownError:
            raise GraphQLError(
                SHUTTING_DOWN_MESSAGE, extensions={"code": SHUTTING_DOWN}
            ) from None
        except Exception:
            raise GraphQLError(
                SAFE_RESOLVER_ERROR,
                extensions={"code": "OPENMED_RESOLVER_ERROR"},
            ) from None

    @strawberry.field
    async def entity_types(self) -> list[EntityType]:
        """Return the canonical entity catalog without loading a model."""
        return [
            EntityType(label=label, policy_label=policy_label_for(label))
            for label in sorted(CANONICAL_LABELS)
        ]

    @strawberry.field
    async def capabilities(
        self, info: Info[OpenMedGraphQLContext, None]
    ) -> Capabilities:
        """Return the capability descriptor without loading a model."""
        try:
            descriptor = await asyncio.to_thread(
                capability_descriptor,
                served_models=info.context.runtime.served_model_ids(),
            )
            return Capabilities.from_descriptor(descriptor)
        except Exception:
            raise GraphQLError(
                SAFE_RESOLVER_ERROR,
                extensions={"code": "OPENMED_RESOLVER_ERROR"},
            ) from None

    @strawberry.field
    async def journey_resources(
        self,
        info: Info[OpenMedGraphQLContext, None],
        resource_type: JourneyResourceKindType,
        namespace: Optional[str] = None,
        purpose: Optional[str] = None,
        role: Optional[str] = None,
        attributes: Optional[list[str]] = None,
        consent_state: Optional[str] = None,
        export_policy: Optional[str] = None,
        first: int = 20,
        after: Optional[str] = None,
        fields: Optional[list[str]] = None,
    ) -> JourneyResourceConnection:
        """List one bounded, principal-bound Journey resource connection.

        Access context comes from the authenticated principal. Access
        arguments may only narrow it; wider requests return a denied state.
        """

        try:
            access_request = JourneyAccessRequest(
                resource_type=JourneyResourceKind(resource_type.value),
                namespace=namespace,
                purpose=purpose,
                role=role,
                attributes=(
                    None if attributes is None else parse_access_attributes(attributes)
                ),
                consent_state=consent_state,
                export_policy=export_policy,
                first=first,
                after=after,
                fields=parse_resource_fields(fields),
            )
            page = info.context.journey_access.list_resources(
                info.context.journey_resources,
                access_request,
                principal=info.context.principal,
                policy=info.context.journey_access_policy,
                transport="graphql",
            )
            return JourneyResourceConnection.from_page(page)
        except Exception:
            raise GraphQLError(
                SAFE_RESOLVER_ERROR,
                extensions={"code": "OPENMED_RESOLVER_ERROR"},
            ) from None


class PrivacySafeSchema(strawberry.Schema):
    """Schema that never sends execution exceptions to a logger."""

    def process_errors(
        self,
        errors: list[GraphQLError],
        execution_context: Any = None,
    ) -> None:
        """Suppress Strawberry's default exception logger to protect PHI."""


# Budgets run first so oversized documents never reach the scope rule, the
# standard graphql-core validation rules, or request admission.
schema = PrivacySafeSchema(
    query=Query,
    extensions=[GraphQLLimitsExtension, FieldScopeExtension, RequestAdmissionExtension],
)


async def _run_analyze(
    runtime: ServiceRuntime,
    payload: AnalyzeRequest,
) -> Mapping[str, Any]:
    from .app import _analyze_payload, _run_with_timeout

    return await _run_with_timeout(
        runtime,
        lambda: runtime.run_model_request(
            payload.model_name,
            payload.keep_alive,
            lambda: _analyze_payload(payload, runtime),
        ),
    )


async def _run_deidentify(
    runtime: ServiceRuntime,
    payload: PIIDeidentifyRequest,
) -> Mapping[str, Any]:
    from .app import _pii_deidentify_payload, _run_with_timeout

    return await _run_with_timeout(
        runtime,
        lambda: runtime.run_model_request(
            payload.model_name,
            payload.keep_alive,
            lambda: _pii_deidentify_payload(payload, runtime),
        ),
    )


def _mapping_items(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _json_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(value)
