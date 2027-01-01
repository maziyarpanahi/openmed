"""Versioned tool schema registry for OpenMed MCP and adapter surfaces.

Built-ins declare a PHI class and whether any supported configuration can
contact a remote service. Open-world hints advertise that capability even
when a particular call runs offline. Cache-only grounding stays closed.
PHI-free tools are local, read-only and non-destructive. State changes always
require a non-read-only declaration and the consent receipt path. Unclassified
extensions default to PHI-capable.
"""

from __future__ import annotations

import logging
import re
import secrets
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib import import_module
from inspect import Parameter, Signature
from threading import RLock
from typing import Any, Literal, Optional

from openmed.core.labels import CANONICAL_LABELS
from openmed.core.pii_i18n import (
    DEFAULT_PII_MODELS,
    INDIC_NER_LANGUAGES,
    SUPPORTED_LANGUAGES,
    USER_SUPPLIED_MODEL_LANGUAGES,
)
from openmed.core.schemas import load_schema
from openmed.mcp.governed_workflows import (
    GOVERNED_MCP_OPERATIONS,
    GOVERNED_MCP_REQUEST_SCHEMA,
    GOVERNED_MCP_RESULT_SCHEMA,
)
from openmed.service.brief import brief_response_schema
from openmed.service.journey_workflows import (
    JOURNEY_WORKFLOW_DEFINITIONS,
    JourneyWorkflowDefinition,
    journey_workflow_output_schema,
    journey_workflow_query_properties,
)
from openmed.structured.decision import (
    DECISION_COMPATIBILITY_POLICY,
    DECISION_RESULT_SCHEMA_VERSION,
    DEFAULT_CALIBRATION_ID,
    decision_request_schema,
    decision_result_schema,
)

JsonSchema = dict[str, Any]
JsonObject = dict[str, Any]

logger = logging.getLogger(__name__)

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_STABILITY_VALUES = frozenset({"experimental", "stable", "deprecated"})
CLINICAL_STAGE_ORDER = (
    "detect",
    "context",
    "sections",
    "relations",
    "ground",
    "export",
    "risk",
)


class ToolSchemaValidationError(ValueError):
    """Raised when a tool payload does not match its declared JSON schema."""


class ToolCompatibilityError(ValueError):
    """Raised when a tool schema change violates registry compatibility rules."""


@dataclass(frozen=True)
class ToolParameter:
    """One callable parameter and its JSON-schema declaration."""

    name: str
    schema: Mapping[str, Any]
    annotation: Any = Any
    default: Any = Parameter.empty
    description: str = ""

    @property
    def required(self) -> bool:
        """Return whether this parameter has no callable default."""

        return self.default is Parameter.empty

    def schema_property(self) -> JsonSchema:
        """Return this parameter's JSON-schema property."""

        payload = deepcopy(dict(self.schema))
        if self.description:
            payload.setdefault("description", self.description)
        if self.default is not Parameter.empty:
            payload.setdefault("default", self.default)
        return payload

    def signature_parameter(self) -> Parameter:
        """Return the inspect signature parameter for a rendered tool."""

        return Parameter(
            self.name,
            kind=Parameter.POSITIONAL_OR_KEYWORD,
            default=self.default,
            annotation=self.annotation,
        )


@dataclass(frozen=True)
class ToolSpec:
    """Canonical schema contract for one OpenMed agent-facing tool."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    version: str = "1.0.0"
    stability: str = "stable"
    parameters: Sequence[ToolParameter] = ()
    title: str = ""
    read_only_hint: bool = False
    destructive_hint: bool = True
    idempotent_hint: bool = False
    open_world_hint: bool = True
    plugin_id: str = ""
    plugin_component_id: str = ""
    phi_class: Literal["phi_free", "phi_capable"] = "phi_capable"

    def __post_init__(self) -> None:
        """Normalize mutable inputs and validate core metadata."""

        if self.phi_class not in ("phi_free", "phi_capable"):
            raise ValueError("invalid tool PHI class")
        if self.phi_class == "phi_free":
            if not self.read_only_hint or self.destructive_hint or self.open_world_hint:
                raise ValueError(
                    "phi_free tools must be read-only, non-destructive and closed-world"
                )
            properties = self.input_schema.get("properties", {})
            if {
                "text",
                "input_text",
                "document",
                "documents",
                "span",
                "spans",
            }.intersection(properties):
                raise ValueError("clinical input requires a phi_capable tool")
        if not _SEMVER_RE.match(self.version):
            raise ValueError(f"tool spec {self.name!r} has invalid semver")
        if self.stability not in _STABILITY_VALUES:
            known = ", ".join(sorted(_STABILITY_VALUES))
            raise ValueError(
                f"tool spec {self.name!r} stability must be one of {known}"
            )
        if bool(self.plugin_id) != bool(self.plugin_component_id):
            raise ValueError(
                f"tool spec {self.name!r} plugin provenance must include "
                "plugin_id and plugin_component_id"
            )
        title = self.title.strip()
        if not title:
            title = self.name.removeprefix("openmed_").replace("_", " ").title()
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "input_schema", deepcopy(dict(self.input_schema)))
        object.__setattr__(self, "output_schema", deepcopy(dict(self.output_schema)))
        object.__setattr__(self, "parameters", tuple(self.parameters))

    @property
    def signature(self) -> Signature:
        """Return the generated Python signature for framework renderers."""

        return Signature(
            [parameter.signature_parameter() for parameter in self.parameters],
            return_annotation=dict[str, Any],
        )

    def annotations(self) -> JsonObject:
        """Return MCP-compatible behavioral annotations for this tool."""

        return {
            "title": self.title,
            "readOnlyHint": self.read_only_hint,
            "destructiveHint": self.destructive_hint,
            "idempotentHint": self.idempotent_hint,
            "openWorldHint": self.open_world_hint,
        }

    @property
    def state_changing(self) -> bool:
        """Return whether invocation may change runtime or durable state."""

        return not self.read_only_hint

    @property
    def requires_consent_receipt(self) -> bool:
        """Return whether the MCP server requires its consent-receipt path."""

        return self.state_changing

    def mcp_output_schema(self) -> JsonSchema:
        """Return the MCP result schema, including structured failures."""

        return {
            "type": "object",
            "anyOf": [
                deepcopy(dict(self.output_schema)),
                {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "error": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "code": {"type": "string"},
                                "message": {"type": "string"},
                            },
                            "required": ["code", "message"],
                        },
                        "is_error": {"type": "boolean", "const": True},
                    },
                    "required": ["error", "is_error"],
                },
            ],
        }

    def document(self) -> JsonObject:
        """Return a machine-readable schema document for this tool."""

        payload: JsonObject = {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "stability": self.stability,
            "phi_class": self.phi_class,
            "input_schema": deepcopy(dict(self.input_schema)),
            "output_schema": deepcopy(dict(self.output_schema)),
            "annotations": self.annotations(),
            "authorization": {
                "state_changing": self.state_changing,
                "consent_receipt_required": self.requires_consent_receipt,
            },
        }
        if self.plugin_id:
            payload["plugin"] = {
                "plugin_id": self.plugin_id,
                "component_id": self.plugin_component_id,
                "qualified_id": f"{self.plugin_id}:{self.plugin_component_id}",
            }
        return payload


@dataclass(frozen=True)
class PluginTool:
    """One plugin-owned MCP tool specification and executable handler.

    Validated SDK components expose a ``openmed_tools`` attribute or zero-arg
    method returning one or more of these declarations. The runtime attaches
    stable plugin provenance to the supplied :class:`ToolSpec` before adding it
    alongside first-party tools.

    Args:
        spec: Versioned schemas and user-facing metadata for the tool.
        handler: Callable returning an object matching ``spec.output_schema``.
    """

    spec: ToolSpec
    handler: Callable[..., Mapping[str, Any]]

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ToolSpec):
            raise TypeError("PluginTool.spec must be a ToolSpec")
        if not callable(self.handler):
            raise TypeError("PluginTool.handler must be callable")


@dataclass(frozen=True)
class WorkflowArtifactSpec:
    """Registered schema for one discoverable workflow artifact."""

    name: str
    schema_id: str
    schema: Mapping[str, Any]
    source_tool: str

    def __post_init__(self) -> None:
        """Detach the stored schema from caller-owned mutable mappings."""

        object.__setattr__(self, "schema", deepcopy(dict(self.schema)))

    def document(self, *, include_schema: bool = False) -> JsonObject:
        """Return discovery metadata and, optionally, the full JSON schema."""

        payload: JsonObject = {
            "name": self.name,
            "schema_id": self.schema_id,
            "source_tool": self.source_tool,
        }
        if include_schema:
            payload["schema"] = deepcopy(dict(self.schema))
        return payload


@dataclass(frozen=True)
class WorkflowSpec:
    """Discovery contract for an MCP prompt/resource workflow."""

    name: str
    description: str
    prompt_name: str
    resource_uri: str
    fixture_uri: str
    stage_order: Sequence[str]
    tools: Sequence[str]
    artifacts: Sequence[WorkflowArtifactSpec]
    version: str = "1.0.0"
    default_execution: str = "local"

    def __post_init__(self) -> None:
        """Normalize sequence fields and validate discoverable identifiers."""

        if not _SEMVER_RE.match(self.version):
            raise ValueError(f"workflow spec {self.name!r} has invalid semver")
        if not self.prompt_name or not self.resource_uri or not self.fixture_uri:
            raise ValueError(f"workflow spec {self.name!r} is not discoverable")
        stage_order = tuple(self.stage_order)
        artifacts = tuple(self.artifacts)
        if tuple(artifact.name for artifact in artifacts) != stage_order:
            raise ValueError(
                f"workflow spec {self.name!r} artifact order must match stage order"
            )
        object.__setattr__(self, "stage_order", stage_order)
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "artifacts", artifacts)

    def artifact(self, name: str) -> WorkflowArtifactSpec:
        """Return the registered artifact schema named *name*."""

        for artifact in self.artifacts:
            if artifact.name == name:
                return artifact
        raise KeyError(f"unknown workflow artifact {self.name!r} {name!r}")

    def document(self, *, include_schemas: bool = False) -> JsonObject:
        """Return the workflow's machine-readable discovery document."""

        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "prompt_name": self.prompt_name,
            "resource_uri": self.resource_uri,
            "fixture_uri": self.fixture_uri,
            "default_execution": self.default_execution,
            "stage_order": list(self.stage_order),
            "tools": list(self.tools),
            "artifacts": [
                artifact.document(include_schema=include_schemas)
                for artifact in self.artifacts
            ],
        }


class ToolRegistry:
    """In-memory registry of named, versioned tool specifications."""

    def __init__(
        self,
        specs: Iterable[ToolSpec] = (),
        workflows: Iterable[WorkflowSpec] = (),
        *,
        plugin_loader: Callable[["ToolRegistry"], Any] | None = None,
    ) -> None:
        self._specs: dict[tuple[str, str], ToolSpec] = {}
        self._workflows: dict[tuple[str, str], WorkflowSpec] = {}
        self._handlers: dict[tuple[str, str], Callable[..., Mapping[str, Any]]] = {}
        self._implementation_ids: dict[tuple[str, str], str] = {}
        self._binding_lock = RLock()
        self._plugin_loader = plugin_loader
        self._plugin_loader_started = False
        self._plugin_loader_lock = RLock()
        for spec in specs:
            self.register(spec)
        for workflow in workflows:
            self.register_workflow(workflow)

    def register(
        self,
        spec: ToolSpec,
        *,
        handler: Callable[..., Mapping[str, Any]] | None = None,
    ) -> None:
        """Register one tool spec version."""

        if not isinstance(spec, ToolSpec):
            raise TypeError("register expects a ToolSpec")
        if handler is not None and not callable(handler):
            raise TypeError("tool handler must be callable")
        key = (spec.name, spec.version)
        with self._binding_lock:
            if key in self._specs:
                raise ValueError(f"duplicate tool spec {spec.name!r} {spec.version!r}")
            self._specs[key] = spec
            if handler is not None:
                self._handlers[key] = handler
                self._implementation_ids[key] = "sha256:" + secrets.token_hex(32)

    def implementation_binding(
        self, name: str, version: str
    ) -> tuple[ToolSpec, Callable[..., Mapping[str, Any]], str]:
        """Capture an exact-version contract, callable and opaque identity.

        Args:
            name: Registered runtime tool name.
            version: Exact registered semantic version; latest is never inferred.

        Returns:
            A detached specification, the registered callable, and a random
            registration identity unrelated to source, configuration or data.
            Identities last for this registry instance; a fresh registration
            requires re-review even when its schemas match.

        Raises:
            KeyError: If the exact version or executable handler is unavailable.
        """

        self._ensure_runtime_plugins()
        key = (name, version)
        with self._binding_lock:
            return (
                deepcopy(self._specs[key]),
                self._handlers[key],
                self._implementation_ids[key],
            )

    def register_workflow(self, spec: WorkflowSpec) -> None:
        """Register one discoverable workflow spec version."""

        key = (spec.name, spec.version)
        if key in self._workflows:
            raise ValueError(f"duplicate workflow spec {spec.name!r} {spec.version!r}")
        unknown_tools = set(spec.tools) - {tool.name for tool in self._specs.values()}
        if unknown_tools:
            unknown = ", ".join(sorted(unknown_tools))
            raise ValueError(
                f"workflow spec {spec.name!r} references unknown tools: {unknown}"
            )
        self._workflows[key] = spec

    def get(self, name: str, version: str | None = None) -> ToolSpec:
        """Return one spec by name and optional version."""

        self._ensure_runtime_plugins()
        if version is not None:
            try:
                return self._specs[(name, version)]
            except KeyError as exc:
                raise KeyError(f"unknown tool spec {name!r} {version!r}") from exc

        candidates = [spec for spec in self._specs.values() if spec.name == name]
        if not candidates:
            raise KeyError(f"unknown tool spec {name!r}")
        return max(candidates, key=lambda spec: _semver_key(spec.version))

    def latest_specs(self) -> tuple[ToolSpec, ...]:
        """Return the latest version of each registered tool, sorted by name."""

        self._ensure_runtime_plugins()
        names = sorted({name for name, _version in self._specs})
        return tuple(self.get(name) for name in names)

    def all_specs(self) -> tuple[ToolSpec, ...]:
        """Return all registered specs sorted by name and semantic version."""

        self._ensure_runtime_plugins()
        return tuple(
            sorted(
                self._specs.values(),
                key=lambda spec: (spec.name, _semver_key(spec.version)),
            )
        )

    def get_workflow(self, name: str, version: str | None = None) -> WorkflowSpec:
        """Return one workflow spec by name and optional version."""

        self._ensure_runtime_plugins()
        if version is not None:
            try:
                return self._workflows[(name, version)]
            except KeyError as exc:
                raise KeyError(f"unknown workflow spec {name!r} {version!r}") from exc

        candidates = [spec for spec in self._workflows.values() if spec.name == name]
        if not candidates:
            raise KeyError(f"unknown workflow spec {name!r}")
        return max(candidates, key=lambda spec: _semver_key(spec.version))

    def workflow_specs(self) -> tuple[WorkflowSpec, ...]:
        """Return all workflow specs sorted by name and semantic version."""

        self._ensure_runtime_plugins()
        return tuple(
            sorted(
                self._workflows.values(),
                key=lambda spec: (spec.name, _semver_key(spec.version)),
            )
        )

    def document(self) -> JsonObject:
        """Return the generated machine-readable registry document."""

        self._ensure_runtime_plugins()
        return {
            "schema_version": "1.2.0",
            "tools": [spec.document() for spec in self.all_specs()],
            "workflows": [spec.document() for spec in self.workflow_specs()],
        }

    def handler(
        self,
        name: str,
        version: str | None = None,
    ) -> Callable[..., Mapping[str, Any]]:
        """Return a plugin-owned handler by tool name and optional version."""

        spec = self.get(name, version)
        try:
            return self._handlers[(spec.name, spec.version)]
        except KeyError as exc:
            raise KeyError(f"tool spec {spec.name!r} has no registry handler") from exc

    def registered_handlers(self) -> dict[str, Callable[..., Mapping[str, Any]]]:
        """Return handlers for the latest plugin-owned tool versions."""

        self._ensure_runtime_plugins()
        handlers: dict[str, Callable[..., Mapping[str, Any]]] = {}
        for spec in self.latest_specs():
            handler = self._handlers.get((spec.name, spec.version))
            if handler is not None:
                handlers[spec.name] = handler
        return handlers

    def _ensure_runtime_plugins(self) -> None:
        loader = self._plugin_loader
        if loader is None or self._plugin_loader_started:
            return
        with self._plugin_loader_lock:
            if self._plugin_loader_started:
                return
            self._plugin_loader_started = True
            try:
                loader(self)
            except Exception as exc:  # pragma: no cover - defensive plugin boundary
                logger.warning(
                    "Failed to wire OpenMed SDK tools: %s",
                    exc.__class__.__name__,
                )


def discover_plugin_tools(
    *,
    registry: ToolRegistry | None = None,
    allow_network_egress: bool = False,
    allow_non_permissive_licenses: bool = False,
    opt_in_plugins: Sequence[str] = (),
) -> tuple[ToolSpec, ...]:
    """Discover validated SDK components and register their MCP tools.

    The SDK registry performs protocol and policy validation before this bridge
    inspects a component's optional ``openmed_tools`` declarations.

    Args:
        registry: Target tool registry. Defaults to :data:`TOOL_REGISTRY`.
        allow_network_egress: Allow SDK plugins declaring network access.
        allow_non_permissive_licenses: Allow restricted plugin licenses.
        opt_in_plugins: Plugin or qualified component ids explicitly enabled.

    Returns:
        Tool specs registered from accepted plugin components.
    """

    try:
        registrations = _iter_sdk_plugins(
            allow_network_egress=allow_network_egress,
            allow_non_permissive_licenses=allow_non_permissive_licenses,
            opt_in_plugins=opt_in_plugins,
        )
    except Exception as exc:  # pragma: no cover - defensive SDK boundary
        logger.warning(
            "Failed to discover OpenMed SDK tools: %s",
            exc.__class__.__name__,
        )
        return ()
    target = registry if registry is not None else TOOL_REGISTRY
    return register_plugin_tools(registrations, registry=target)


def register_plugin_tools(
    registrations: Iterable[Any],
    *,
    registry: ToolRegistry,
) -> tuple[ToolSpec, ...]:
    """Register tools exposed by validated SDK component registrations."""

    registered: list[ToolSpec] = []
    for registration in registrations:
        try:
            declarations = _plugin_tool_declarations(registration.component)
            metadata = registration.metadata
            for declaration in declarations:
                spec = replace(
                    declaration.spec,
                    plugin_id=metadata.plugin_id,
                    plugin_component_id=metadata.component_id,
                )
                key = (spec.name, spec.version)
                with registry._plugin_loader_lock:
                    existing = registry._specs.get(key)
                    if existing is None:
                        registry.register(spec, handler=declaration.handler)
                    elif existing != spec:
                        raise ValueError(
                            f"plugin tool conflicts with registered tool {spec.name!r}"
                        )
                registered.append(spec)
        except Exception as exc:
            logger.warning(
                "Failed to wire OpenMed SDK tools for %s: %s",
                _safe_registration_id(registration),
                exc.__class__.__name__,
            )
    return tuple(registered)


def _plugin_tool_declarations(component: Any) -> tuple[PluginTool, ...]:
    value = getattr(component, "openmed_tools", ())
    if callable(value) and not isinstance(value, PluginTool):
        value = value()
    if isinstance(value, PluginTool):
        return (value,)
    if value is None:
        return ()
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping)):
        declarations = tuple(value)
        if any(not isinstance(item, PluginTool) for item in declarations):
            raise TypeError("openmed_tools must contain PluginTool declarations")
        return declarations
    raise TypeError("openmed_tools must be a PluginTool or iterable of PluginTool")


def _iter_sdk_plugins(**policy: Any) -> tuple[Any, ...]:
    """Return SDK registrations without importing plugins at module import."""

    try:
        plugin_registry = import_module("openmed.plugins.registry")
    except ModuleNotFoundError as exc:
        if exc.name in {"openmed.plugins.protocols", "openmed.plugins.registry"}:
            return ()
        raise
    return tuple(plugin_registry.iter_plugins(None, **policy))


def _safe_registration_id(registration: Any) -> str:
    try:
        value = registration.metadata.qualified_id
    except Exception:
        return "<unknown>"
    return value if isinstance(value, str) and value else "<unknown>"


def _default_plugin_tool_loader(registry: ToolRegistry) -> None:
    discover_plugin_tools(registry=registry)


def input_schema(parameters: Sequence[ToolParameter]) -> JsonSchema:
    """Build an object input schema from canonical parameters."""

    required = [parameter.name for parameter in parameters if parameter.required]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            parameter.name: parameter.schema_property() for parameter in parameters
        },
        "required": required,
    }


def render_mcp_tool(
    spec: ToolSpec,
    handler: Callable[..., JsonObject],
) -> Callable[..., JsonObject]:
    """Render a FastMCP-compatible callable from a tool spec and handler."""

    def _tool(*args: Any, **kwargs: Any) -> JsonObject:
        bound = spec.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return invoke_tool(spec, handler, **bound.arguments)

    _tool.__name__ = f"_{spec.name}_tool"
    _tool.__doc__ = spec.description
    _tool.__signature__ = spec.signature  # type: ignore[attr-defined]
    _tool.__annotations__ = {
        parameter.name: parameter.annotation for parameter in spec.parameters
    }
    _tool.__annotations__["return"] = dict[str, Any]
    return _tool


def invoke_tool(
    spec: ToolSpec,
    handler: Callable[..., JsonObject],
    **kwargs: Any,
) -> JsonObject:
    """Invoke a tool handler and validate its structured output."""

    result = handler(**kwargs)
    return validate_tool_output(spec, result)


def validate_registered_tool_output(name: str, payload: Any) -> JsonObject:
    """Validate an output payload against the latest registered spec for *name*."""

    return validate_tool_output(TOOL_REGISTRY.get(name), payload)


def validate_registered_tool_input(name: str, payload: Any) -> JsonObject:
    """Validate an input payload against the latest registered spec for *name*."""

    return validate_tool_input(TOOL_REGISTRY.get(name), payload)


def validate_tool_input(spec: ToolSpec, payload: Any) -> JsonObject:
    """Validate input against an injected, pinned tool specification.

    Args:
        spec: Registered specification selected by the host.
        payload: Process-local tool arguments.

    Returns:
        A validated argument mapping.
    """

    errors: list[str] = []
    _validate_schema(payload, spec.input_schema, "$", errors)
    if errors:
        preview = "; ".join(errors[:4])
        raise ToolSchemaValidationError(
            f"{spec.name} input failed schema {spec.version}: {preview}"
        )
    if not isinstance(payload, Mapping):
        raise ToolSchemaValidationError(f"{spec.name} input must be an object")
    return dict(payload)


def validate_registered_workflow_artifact(
    workflow_name: str,
    artifact_name: str,
    payload: Any,
) -> JsonObject:
    """Validate one artifact against its registered workflow schema."""

    workflow = TOOL_REGISTRY.get_workflow(workflow_name)
    artifact = workflow.artifact(artifact_name)
    errors: list[str] = []
    _validate_schema(payload, artifact.schema, "$", errors)
    if errors:
        preview = "; ".join(errors[:4])
        raise ToolSchemaValidationError(
            f"{workflow.name}.{artifact.name} failed schema "
            f"{artifact.schema_id}: {preview}"
        )
    if not isinstance(payload, Mapping):
        raise ToolSchemaValidationError(
            f"{workflow.name}.{artifact.name} must be an object"
        )
    return dict(payload)


def validate_tool_output(spec: ToolSpec, payload: Any) -> JsonObject:
    """Validate a tool output payload against its declared schema."""

    errors: list[str] = []
    _validate_schema(payload, spec.output_schema, "$", errors)
    if errors:
        preview = "; ".join(errors[:4])
        raise ToolSchemaValidationError(
            f"{spec.name} output failed schema {spec.version}: {preview}"
        )
    if not isinstance(payload, Mapping):
        raise ToolSchemaValidationError(f"{spec.name} output must be an object")
    return dict(payload)


def render_tool_registry_document(
    registry: ToolRegistry | None = None,
) -> JsonObject:
    """Return the generated registry resource payload."""

    return (registry or TOOL_REGISTRY).document()


def render_adapter_tool_definitions(
    adapter: str,
    specs: Iterable[ToolSpec] | None = None,
) -> tuple[JsonObject, ...]:
    """Render dependency-light adapter tool definitions from registry specs."""

    normalized = str(adapter).strip().lower().replace("-", "_")
    return tuple(
        _adapter_definition(normalized, spec)
        for spec in (
            tuple(specs) if specs is not None else TOOL_REGISTRY.latest_specs()
        )
    )


def render_langchain_tool_definitions(
    specs: Iterable[ToolSpec] | None = None,
) -> tuple[JsonObject, ...]:
    """Render LangChain-compatible JSON tool definitions."""

    return render_adapter_tool_definitions("langchain", specs=specs)


def render_graph_orchestration_tool_definitions(
    specs: Iterable[ToolSpec] | None = None,
) -> tuple[JsonObject, ...]:
    """Render state-graph adapter definitions from canonical tool specs."""

    return render_adapter_tool_definitions("graph_orchestration", specs=specs)


def render_search_pipeline_tool_definitions(
    specs: Iterable[ToolSpec] | None = None,
) -> tuple[JsonObject, ...]:
    """Render modular-search adapter definitions from canonical tool specs."""

    return render_adapter_tool_definitions("search_pipeline", specs=specs)


def render_presidio_tool_definitions(
    specs: Iterable[ToolSpec] | None = None,
) -> tuple[JsonObject, ...]:
    """Render Presidio-adapter JSON tool definitions."""

    return render_adapter_tool_definitions("presidio", specs=specs)


def check_tool_registry_compatibility(
    previous: Iterable[ToolSpec],
    current: Iterable[ToolSpec],
) -> None:
    """Raise if *current* breaks tool schemas without a semantic version bump."""

    previous_by_name = _latest_by_name(previous)
    current_by_name = _latest_by_name(current)
    errors: list[str] = []

    for name, old_spec in previous_by_name.items():
        new_spec = current_by_name.get(name)
        if new_spec is None:
            errors.append(f"{name}: tool was removed")
            continue

        old_key = _semver_key(old_spec.version)
        new_key = _semver_key(new_spec.version)
        if new_key < old_key:
            errors.append(
                f"{name}: version regressed from {old_spec.version} "
                f"to {new_spec.version}"
            )
            continue

        breaking = [
            *_schema_breaks(old_spec.input_schema, new_spec.input_schema, "input"),
            *_schema_breaks(old_spec.output_schema, new_spec.output_schema, "output"),
        ]
        schema_changed = (
            old_spec.input_schema != new_spec.input_schema
            or old_spec.output_schema != new_spec.output_schema
        )
        if breaking and new_key == old_key:
            errors.extend(
                f"{name}: breaking schema change without version bump: {issue}"
                for issue in breaking
            )
        elif breaking and new_key[0] == old_key[0]:
            errors.extend(
                f"{name}: breaking schema change requires major version bump: {issue}"
                for issue in breaking
            )
        elif schema_changed and new_key == old_key:
            errors.append(f"{name}: schema changed without version bump")

    if errors:
        raise ToolCompatibilityError("; ".join(errors))


def _adapter_definition(adapter: str, spec: ToolSpec) -> JsonObject:
    return {
        "adapter": adapter,
        "name": spec.name,
        "description": spec.description,
        "version": spec.version,
        "stability": spec.stability,
        "input_schema": deepcopy(dict(spec.input_schema)),
        "output_schema": deepcopy(dict(spec.output_schema)),
    }


def _latest_by_name(specs: Iterable[ToolSpec]) -> dict[str, ToolSpec]:
    latest: dict[str, ToolSpec] = {}
    for spec in specs:
        existing = latest.get(spec.name)
        if existing is None or _semver_key(spec.version) > _semver_key(
            existing.version
        ):
            latest[spec.name] = spec
    return latest


def _semver_key(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version)
    if match is None:
        raise ValueError(f"invalid semver {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _schema_breaks(
    old_schema: Mapping[str, Any],
    new_schema: Mapping[str, Any],
    direction: str,
) -> list[str]:
    errors: list[str] = []
    old_properties = dict(old_schema.get("properties") or {})
    new_properties = dict(new_schema.get("properties") or {})
    old_required = set(_as_str_sequence(old_schema.get("required") or ()))
    new_required = set(_as_str_sequence(new_schema.get("required") or ()))

    for name in sorted(old_required):
        if name not in new_properties:
            errors.append(f"{direction}.{name} required property removed")

    if direction == "input":
        for name in sorted(new_required - old_required):
            errors.append(f"input.{name} new required property added")

    for name, old_property in sorted(old_properties.items()):
        if name not in new_properties:
            errors.append(f"{direction}.{name} property removed")
            continue
        if _schema_type(old_property) != _schema_type(new_properties[name]):
            errors.append(f"{direction}.{name} type changed")
        old_enum = tuple(old_property.get("enum") or ())
        new_enum = tuple(new_properties[name].get("enum") or ())
        if old_enum and new_enum and not set(old_enum) <= set(new_enum):
            errors.append(f"{direction}.{name} enum narrowed")

    if (
        old_schema.get("additionalProperties", True) is True
        and new_schema.get("additionalProperties", True) is False
    ):
        errors.append(f"{direction}.additionalProperties narrowed")

    return errors


def _schema_type(schema: Mapping[str, Any]) -> Any:
    if "type" in schema:
        value = schema["type"]
        if isinstance(value, list):
            return tuple(sorted(str(item) for item in value))
        return value
    if "anyOf" in schema:
        return tuple(_schema_type(item) for item in schema["anyOf"])
    return None


def _validate_schema(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    errors: list[str],
) -> None:
    if "anyOf" in schema:
        nested_errors: list[list[str]] = []
        for option in schema["anyOf"]:
            option_errors: list[str] = []
            _validate_schema(value, option, path, option_errors)
            if not option_errors:
                return
            nested_errors.append(option_errors)
        first = nested_errors[0][0] if nested_errors and nested_errors[0] else ""
        errors.append(f"{path}: did not match any allowed schema ({first})")
        return

    expected = schema.get("type")
    if expected is not None and not _matches_json_type(value, expected):
        errors.append(
            f"{path}: expected {_type_label(expected)}, got {type(value).__name__}"
        )
        return

    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(item) for item in schema["enum"])
        errors.append(f"{path}: expected one of {allowed}")
        return

    if isinstance(value, Mapping):
        properties = dict(schema.get("properties") or {})
        for required in _as_str_sequence(schema.get("required") or ()):
            if required not in value:
                errors.append(f"{path}.{required}: missing required property")
        for key, item in value.items():
            key_path = f"{path}.{key}"
            if key in properties:
                _validate_schema(item, properties[key], key_path, errors)
                continue
            additional = schema.get("additionalProperties", True)
            if additional is False:
                errors.append(f"{key_path}: unexpected property")
            elif isinstance(additional, Mapping):
                _validate_schema(item, additional, key_path, errors)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                _validate_schema(item, item_schema, f"{path}[{index}]", errors)

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and value < minimum:
            errors.append(f"{path}: value below minimum {minimum}")
        if maximum is not None and value > maximum:
            errors.append(f"{path}: value above maximum {maximum}")


def _matches_json_type(value: Any, expected: Any) -> bool:
    if isinstance(expected, Sequence) and not isinstance(expected, str):
        return any(_matches_json_type(value, item) for item in expected)
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        )
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _type_label(expected: Any) -> str:
    if isinstance(expected, Sequence) and not isinstance(expected, str):
        return " or ".join(str(item) for item in expected)
    return str(expected)


def _as_str_sequence(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value)
    return ()


def _schema(json_type: Any, **kwargs: Any) -> JsonSchema:
    payload: JsonSchema = {"type": json_type}
    payload.update(kwargs)
    return payload


def _nullable(json_type: str, **kwargs: Any) -> JsonSchema:
    return _schema([json_type, "null"], **kwargs)


def _object(
    *,
    properties: Mapping[str, Any] | None = None,
    required: Sequence[str] = (),
    additional: bool | Mapping[str, Any] = True,
) -> JsonSchema:
    return {
        "type": "object",
        "properties": dict(properties or {}),
        "required": list(required),
        "additionalProperties": additional,
    }


def _array(items: Mapping[str, Any]) -> JsonSchema:
    return {"type": "array", "items": dict(items)}


def _policy_receipt_schema(description: str) -> JsonSchema:
    """Return the bundled policy receipt schema with local refs inlined."""

    schema = load_schema("policy_receipt")
    definitions = schema.pop("$defs", {})
    for metadata_key in ("$id", "$schema", "schema_version", "title"):
        schema.pop(metadata_key, None)

    def inline(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                return inline(deepcopy(definitions[ref[len("#/$defs/") :]]))
            return {key: inline(value) for key, value in node.items()}
        if isinstance(node, list):
            return [inline(item) for item in node]
        return node

    inlined = inline(schema)
    inlined["description"] = description
    return inlined


def _openmed_span_schema() -> JsonSchema:
    """Return the canonical span schema for a nested tool contract."""

    schema = load_schema("span")
    for metadata_key in ("$id", "$schema", "schema_version", "title"):
        schema.pop(metadata_key, None)
    schema["properties"]["canonical_label"]["enum"] = sorted(CANONICAL_LABELS)
    # A nested schema cannot keep root-relative ``#/$defs`` pointers, so the
    # EvidenceRef definition is inlined into the evidence item schema.
    definitions = schema.pop("$defs", {})
    evidence = schema["properties"]["evidence"]
    items = evidence.get("items")
    if isinstance(items, Mapping) and "$ref" in items:
        evidence["items"] = definitions[items["$ref"].rsplit("/", 1)[-1]]
    return schema


def _parameter(
    name: str,
    schema: Mapping[str, Any],
    annotation: Any,
    default: Any = Parameter.empty,
    description: str = "",
) -> ToolParameter:
    return ToolParameter(
        name=name,
        schema=schema,
        annotation=annotation,
        default=default,
        description=description,
    )


_TEXT_PARAMETER = _parameter(
    "text",
    _schema("string"),
    str,
    description="Clinical text to process.",
)
_MODEL_NAME_PARAMETER = _parameter(
    "model_name",
    _schema("string"),
    str,
    "disease_detection_superclinical",
    "OpenMed model registry key, local model path, or model identifier.",
)
_PII_MODEL_NAME_PARAMETER = _parameter(
    "model_name",
    _schema("string"),
    str,
    DEFAULT_PII_MODELS["en"],
    "PII model registry key, local model path, or model identifier.",
)
_CONFIDENCE_PARAMETER = _parameter(
    "confidence_threshold",
    _nullable("number", minimum=0.0, maximum=1.0),
    Optional[float],
    0.0,
    "Minimum confidence score for returned entities.",
)
_PII_CONFIDENCE_PARAMETER = _parameter(
    "confidence_threshold",
    _schema("number", minimum=0.0, maximum=1.0),
    float,
    0.5,
    "Minimum confidence score for returned PII entities.",
)
_DEID_CONFIDENCE_PARAMETER = _parameter(
    "confidence_threshold",
    _schema("number", minimum=0.0, maximum=1.0),
    float,
    0.7,
    "Minimum confidence score for de-identification.",
)
_KEEP_ALIVE_PARAMETER = _parameter(
    "keep_alive",
    _nullable("string"),
    Optional[str],
    None,
    "Optional model keep-alive duration for the service runtime.",
)
_LANG_PARAMETER = _parameter(
    "lang",
    _schema(
        "string",
        enum=sorted(
            SUPPORTED_LANGUAGES | INDIC_NER_LANGUAGES | USER_SUPPLIED_MODEL_LANGUAGES
        ),
    ),
    str,
    "en",
    "PII language code.",
)
_NORMALIZE_ACCENTS_PARAMETER = _parameter(
    "normalize_accents",
    _nullable("boolean"),
    Optional[bool],
    None,
    "Override language-specific accent normalization.",
)

_ENTITY_OUTPUT = _object(
    properties={
        "text": _schema("string"),
        "label": _schema("string"),
        "confidence": _schema("number"),
        "start": _nullable("integer"),
        "end": _nullable("integer"),
        "metadata": _object(),
    },
    required=("text", "label", "confidence", "start", "end", "metadata"),
)
_PREDICTION_OUTPUT = _object(
    properties={
        "text": _schema("string"),
        "entities": _array(_ENTITY_OUTPUT),
        "model_name": _schema("string"),
        "timestamp": _schema("string"),
        "processing_time": _nullable("number"),
        "metadata": _nullable("object"),
    },
    required=(
        "text",
        "entities",
        "model_name",
        "timestamp",
        "processing_time",
        "metadata",
    ),
)
_PII_EXTRACTION_OUTPUT = _object(
    properties={
        **_PREDICTION_OUTPUT["properties"],
        "receipt": _policy_receipt_schema(
            "Value-free policy receipt (receipt_type pii_extraction): model, "
            "language and span counts by canonical label, never text or scores. "
            "Unsigned (signature null): the MCP server holds no receipt key."
        ),
    },
    required=(*_PREDICTION_OUTPUT["required"], "receipt"),
)
_PII_ENTITY_OUTPUT = _object(
    properties={
        **_ENTITY_OUTPUT["properties"],
        "entity_type": _schema("string"),
        "redacted_text": _nullable("string"),
        "canonical_label": _nullable("string"),
        "sources": _array(_schema("string")),
        "evidence": _object(),
        "threshold": _nullable("number"),
        "action": _nullable("string"),
        "surrogate": _nullable("string"),
        "reversible_id": _schema("string"),
    },
    required=(
        "text",
        "label",
        "entity_type",
        "start",
        "end",
        "confidence",
        "redacted_text",
        "canonical_label",
        "sources",
        "evidence",
        "threshold",
        "action",
        "surrogate",
        "metadata",
    ),
)
_DEIDENTIFY_OUTPUT = _object(
    properties={
        "original_text": _schema("string"),
        "deidentified_text": _schema("string"),
        "pii_entities": _array(_PII_ENTITY_OUTPUT),
        "method": _schema("string"),
        "timestamp": _schema("string"),
        "num_entities_redacted": _schema("integer"),
        "metadata": _object(),
        "audit_report": _nullable("object"),
        "mapping": _object(additional=_schema("string")),
        "receipt": _policy_receipt_schema(
            "Value-free policy receipt of the de-identification result: policy, "
            "method, model, detectors and span counts by canonical label, never "
            "text. Unsigned (signature null): the MCP server holds no receipt key."
        ),
    },
    required=(
        "original_text",
        "deidentified_text",
        "pii_entities",
        "method",
        "timestamp",
        "num_entities_redacted",
        "metadata",
        "audit_report",
        "receipt",
    ),
)
_MODEL_INFO_OUTPUT = _object(
    properties={
        "key": _schema("string"),
        "model_id": _schema("string"),
        "display_name": _schema("string"),
        "category": _schema("string"),
        "specialization": _schema("string"),
        "description": _schema("string"),
        "entity_types": _array(_schema("string")),
        "size_category": _schema("string"),
        "size_mb": _nullable("integer"),
    },
    required=(
        "key",
        "model_id",
        "display_name",
        "category",
        "specialization",
        "description",
        "entity_types",
        "size_category",
        "size_mb",
    ),
)
_LIST_MODELS_OUTPUT = _object(
    properties={
        "count": _schema("integer"),
        "returned": _schema("integer"),
        "models": _array(_MODEL_INFO_OUTPUT),
    },
    required=("count", "returned", "models"),
)
_PII_LANGUAGE_OUTPUT = _object(
    properties={
        "code": _schema("string"),
        "name": _schema("string"),
        "default_pii_model": _schema("string"),
        "model_count": _schema("integer"),
    },
    required=("code", "name", "default_pii_model", "model_count"),
)
_LIST_PII_LANGUAGES_OUTPUT = _object(
    properties={
        "count": _schema("integer"),
        "languages": _array(_PII_LANGUAGE_OUTPUT),
    },
    required=("count", "languages"),
)
_GENERIC_OBJECT_OUTPUT = _object()
_WORKFLOW_TRACE_STEP_OUTPUT = _object(
    properties={
        "step_id": _schema("string"),
        "tool": _schema("string"),
        "status": _schema(
            "string",
            enum=["completed", "failed", "resumed", "skipped"],
        ),
        "duration_ms": _schema("number"),
        "retry_count": _schema("integer"),
        "attempt_count": _schema("integer"),
        "input_handles": _array(_schema("string")),
        "output_handle": _nullable("string"),
        "error_type": _schema("string"),
        "resumed": _schema("boolean"),
    },
    required=("step_id", "tool", "status", "duration_ms", "retry_count"),
)
_WORKFLOW_RESULT_OUTPUT = _object(
    properties={
        "schema_version": _schema("string"),
        "session_id": _schema("string"),
        "workflow_id": _schema("string"),
        "status": _schema("string", enum=["completed", "failed"]),
        "handles": _object(),
        "final_handle": _nullable("string"),
        "final_output": {},
        "outputs": _object(),
        "trace": _array(_WORKFLOW_TRACE_STEP_OUTPUT),
    },
    required=(
        "schema_version",
        "session_id",
        "workflow_id",
        "status",
        "handles",
        "final_handle",
        "final_output",
        "outputs",
        "trace",
    ),
)
_OPENMED_SPAN_OUTPUT = _openmed_span_schema()
#: Major version of every tool whose input or output embeds the span schema.
#: 5.0 span evidence is a list of EvidenceRef locators (span schema version 2),
#: an incompatible change to those schemas.
SPAN_EVIDENCE_TOOL_VERSION = "2.0.0"
_CLINICAL_STAGE_SCHEMA = _schema(
    "string",
    enum=list(CLINICAL_STAGE_ORDER),
)
_CLINICAL_CONTRACT_ERROR_OUTPUT = _object(
    properties={
        "code": _schema("string"),
        "message": _schema("string"),
        "stage": _nullable(
            "string",
            enum=[*CLINICAL_STAGE_ORDER, None],
        ),
        "details": _object(),
    },
    required=("code", "message", "stage", "details"),
    additional=False,
)
_CLINICAL_ERROR_OR_NULL = {"anyOf": [_CLINICAL_CONTRACT_ERROR_OUTPUT, _schema("null")]}
_CLINICAL_TRACE_OUTPUT = _object(
    properties={
        "stage": _CLINICAL_STAGE_SCHEMA,
        "status": _schema("string", enum=["planned", "completed"]),
    },
    required=("stage", "status"),
    additional=False,
)
_GROUND_OUTPUT = _object(
    properties={
        "schema_version": _schema("string", enum=["openmed.ground.v2"]),
        "status": _schema(
            "string",
            enum=["completed", "failed", "unimplemented"],
        ),
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "grounded_concepts": _array(_object()),
        "error": _CLINICAL_ERROR_OR_NULL,
    },
    required=("schema_version", "status", "spans", "grounded_concepts", "error"),
    additional=False,
)
_GROUNDING_CONCEPT_OUTPUT = _object(
    properties={
        "span": _object(
            properties={
                "start": _schema("integer", minimum=0),
                "end": _schema("integer", minimum=0),
            },
            required=("start", "end"),
            additional=False,
        ),
        "start": _schema("integer", minimum=0),
        "end": _schema("integer", minimum=0),
        "surface": _schema("string"),
        "surface_text": _schema("string"),
        "text": _schema("string"),
        "system": _schema("string"),
        "system_uri": _nullable("string"),
        "code": _nullable("string"),
        "display": _nullable("string"),
        "confidence": _schema("number", minimum=0.0, maximum=1.0),
        "score": _schema("number", minimum=0.0, maximum=1.0),
        "candidates": _array(_object()),
        "top_k": _array(_object()),
        "provenance": _object(),
        "section_context": _nullable("string"),
    },
    required=(
        "span",
        "start",
        "end",
        "surface",
        "surface_text",
        "text",
        "system",
        "system_uri",
        "code",
        "display",
        "confidence",
        "score",
        "candidates",
        "top_k",
        "provenance",
        "section_context",
    ),
    additional=False,
)
_GROUNDING_FACADE_OUTPUT = _object(
    properties={
        "schema_version": _schema("string", enum=["openmed.grounding.v1"]),
        "systems": _array(_schema("string")),
        "language": _schema("string"),
        "lang": _schema("string"),
        "top_k": _schema("integer", minimum=1),
        "offline": _schema("boolean"),
        "spans": _array(_object()),
        "concepts": _array(_GROUNDING_CONCEPT_OUTPUT),
        "grounded_concepts": _array(_GROUNDING_CONCEPT_OUTPUT),
    },
    required=(
        "schema_version",
        "systems",
        "language",
        "lang",
        "top_k",
        "offline",
        "spans",
        "concepts",
        "grounded_concepts",
    ),
    additional=False,
)
_EXPORT_FHIR_OUTPUT = _object(
    properties={
        "schema_version": _schema("string", enum=["openmed.export_fhir.v2"]),
        "status": _schema(
            "string",
            enum=["completed", "failed", "unimplemented"],
        ),
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "bundle": _object(),
        "resource_count": _schema("integer", minimum=0),
        "error": _CLINICAL_ERROR_OR_NULL,
    },
    required=(
        "schema_version",
        "status",
        "spans",
        "bundle",
        "resource_count",
        "error",
    ),
    additional=False,
)
_RISK_SCORE_OUTPUT = _object(
    properties={
        "schema_version": _schema("string", enum=["openmed.risk_score.v2"]),
        "status": _schema(
            "string",
            enum=["completed", "failed", "unimplemented"],
        ),
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "risk_report": _object(),
        "error": _CLINICAL_ERROR_OR_NULL,
    },
    required=("schema_version", "status", "spans", "risk_report", "error"),
    additional=False,
)
_CLINICAL_PIPELINE_OUTPUT = _object(
    properties={
        "schema_version": _schema(
            "string",
            enum=["openmed.clinical_pipeline.v2"],
        ),
        "status": _schema(
            "string",
            enum=["planned", "completed", "rejected", "failed"],
        ),
        "stages": _array(_CLINICAL_STAGE_SCHEMA),
        "artifacts": _object(),
        "final_output": {},
        "error": _CLINICAL_ERROR_OR_NULL,
        "trace": _array(_CLINICAL_TRACE_OUTPUT),
    },
    required=(
        "schema_version",
        "status",
        "stages",
        "artifacts",
        "final_output",
        "error",
        "trace",
    ),
    additional=False,
)
_DEIDENTIFIED_HANDOFF_OUTPUT = _object(
    properties={
        "schema_version": _schema(
            "string",
            enum=["openmed.deidentified_handoff.v1"],
        ),
        "deidentified_text": _schema("string"),
        "source_text_hash": _schema("string"),
    },
    required=("schema_version", "deidentified_text", "source_text_hash"),
    additional=False,
)
_DETECT_ARTIFACT_OUTPUT = _object(
    properties={
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "model_name": _schema("string"),
        "entity_count": _schema("integer", minimum=0),
    },
    required=("spans", "model_name", "entity_count"),
    additional=False,
)
_CONTEXT_ARTIFACT_OUTPUT = _object(
    properties={
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "context_count": _schema("integer", minimum=0),
    },
    required=("spans", "context_count"),
    additional=False,
)
_SECTION_ARTIFACT_OUTPUT = _object(
    properties={
        "label": _schema("string"),
        "start": _schema("integer", minimum=0),
        "end": _schema("integer", minimum=0),
    },
    required=("label", "start", "end"),
)
_SECTIONS_ARTIFACT_OUTPUT = _object(
    properties={
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "sections": _array(_SECTION_ARTIFACT_OUTPUT),
    },
    required=("spans", "sections"),
    additional=False,
)
_RELATIONS_ARTIFACT_OUTPUT = _object(
    properties={
        "spans": _array(_OPENMED_SPAN_OUTPUT),
        "relations": _array(_object()),
    },
    required=("spans", "relations"),
    additional=False,
)
_SPAN_ARRAY_OR_NULL = {"anyOf": [_array(_OPENMED_SPAN_OUTPUT), _schema("null")]}
_STRING_ARRAY_OR_NULL = {"anyOf": [_array(_schema("string")), _schema("null")]}
_OBJECT_ARRAY_OR_NULL = {"anyOf": [_array(_object()), _schema("null")]}
_CLINICAL_STAGES_PARAMETER = _parameter(
    "stages",
    {
        "type": "array",
        "items": _CLINICAL_STAGE_SCHEMA,
        "minItems": 1,
        "uniqueItems": True,
    },
    list[str],
    description=(
        "Clinical workflow stages in canonical order: detect, context, sections, "
        "relations, ground, export, risk."
    ),
)
_CLINICAL_SPANS_PARAMETER = _parameter(
    "spans",
    _array(_OPENMED_SPAN_OUTPUT),
    list[dict[str, Any]],
    description="Canonical, text-free OpenMedSpan artifacts to process.",
)
_FHIR_RESOURCE_SCHEMA = _object(
    properties={"resourceType": _schema("string")},
    required=("resourceType",),
    additional=True,
)
_FHIR_BUNDLE_ENTRY_OUTPUT = _object(
    properties={
        "fullUrl": _schema("string"),
        "resource": _object(),
        "request": _nullable("object"),
    },
    required=("fullUrl", "resource"),
)
_FHIR_BUNDLE_OUTPUT = _object(
    properties={
        "resourceType": _schema("string", enum=["Bundle"]),
        "type": _schema("string"),
        "entry": _array(_FHIR_BUNDLE_ENTRY_OUTPUT),
    },
    required=("resourceType", "type", "entry"),
)
_QUASI_IDENTIFIER_OUTPUT = _object(
    properties={
        "record_index": _schema("integer"),
        "record_id": _nullable("string"),
        "category": _schema("string"),
        "value": _schema("string"),
        "normalized_value": _schema("string"),
        "source": _schema("string"),
        "start": _nullable("integer"),
        "end": _nullable("integer"),
        "section": _nullable("string"),
    },
    required=(
        "record_index",
        "record_id",
        "category",
        "value",
        "normalized_value",
        "source",
        "start",
        "end",
        "section",
    ),
)
_QUASI_IDENTIFIER_KEY_OUTPUT = _object(
    properties={
        "category": _schema("string"),
        "values": _array(_schema("string")),
    },
    required=("category", "values"),
)
_SINGLETON_RECORD_OUTPUT = _object(
    properties={
        "record_index": _schema("integer"),
        "record_id": _nullable("string"),
        "effective_k": _schema("integer"),
        "quasi_identifier_key": _array(_QUASI_IDENTIFIER_KEY_OUTPUT),
    },
    required=(
        "record_index",
        "record_id",
        "effective_k",
        "quasi_identifier_key",
    ),
)
_RISK_REPORT_OUTPUT = _object(
    properties={
        "leakage_rate": _schema("number"),
        "reid_rate": _schema("number"),
        "k_min": _schema("integer"),
        "singleton_records": _array(_SINGLETON_RECORD_OUTPUT),
        "quasi_identifiers": _array(_QUASI_IDENTIFIER_OUTPUT),
    },
    required=(
        "leakage_rate",
        "reid_rate",
        "k_min",
        "singleton_records",
        "quasi_identifiers",
    ),
)
_AUDIT_SPAN_OUTPUT = _object(
    properties={
        "start": _schema("integer"),
        "end": _schema("integer"),
        "label": _schema("string"),
        "canonical_label": _schema("string"),
        "sources": _array(_schema("string")),
        "confidence": _schema("number"),
        "threshold": _schema("number"),
        "action": _schema("string"),
        "surrogate": _nullable("string"),
        "text_hash": _schema("string"),
        "evidence": _object(),
        "context": _object(),
    },
    required=(
        "start",
        "end",
        "label",
        "canonical_label",
        "sources",
        "confidence",
        "threshold",
        "action",
        "surrogate",
        "text_hash",
    ),
)
_AUDIT_SIGNATURE_OUTPUT = _object(
    properties={
        "key_id": _schema("string"),
        "algorithm": _schema("string"),
        "value": _schema("string"),
    },
    required=("key_id", "algorithm", "value"),
)
_SIGNED_AUDIT_REPORT_OUTPUT = _object(
    properties={
        "policy": _schema("string"),
        "resolved_profile": _object(),
        "detectors": _array(_object()),
        "safety_sweep": _object(),
        "spans": _array(_AUDIT_SPAN_OUTPUT),
        "thresholds": _object(),
        "residual_risk": _object(),
        "openmed_version": _schema("string"),
        "manifest_hash": _schema("string"),
        "document_length": _schema("integer"),
        "input_hash": _schema("string"),
        "deidentified_text_hash": _schema("string"),
        "repro_hash": _schema("string"),
        "signature": _AUDIT_SIGNATURE_OUTPUT,
    },
    required=(
        "policy",
        "spans",
        "openmed_version",
        "manifest_hash",
        "document_length",
        "input_hash",
        "deidentified_text_hash",
        "repro_hash",
        "signature",
    ),
)


def _tool_spec(
    *,
    name: str,
    title: str,
    description: str,
    parameters: Sequence[ToolParameter],
    output_schema: Mapping[str, Any],
    phi_class: Literal["phi_free", "phi_capable"],
    read_only_hint: bool,
    destructive_hint: bool = False,
    idempotent_hint: bool = True,
    network_egress: bool = False,
    version: str = "1.0.0",
) -> ToolSpec:
    return ToolSpec(
        name=name,
        title=title,
        description=description,
        input_schema=input_schema(parameters),
        output_schema=output_schema,
        parameters=parameters,
        version=version,
        read_only_hint=read_only_hint,
        destructive_hint=destructive_hint,
        idempotent_hint=idempotent_hint,
        open_world_hint=network_egress,
        phi_class=phi_class,
    )


def _journey_workflow_tool_spec(
    definition: JourneyWorkflowDefinition,
) -> ToolSpec:
    """Build one read-only Journey tool from the shared workflow contract."""

    properties = journey_workflow_query_properties(definition)
    parameters = (
        _parameter(
            "namespace",
            properties["namespace"],
            str,
            "default",
        ),
        _parameter(
            "purpose",
            properties["purpose"],
            str,
            "care_review",
        ),
        _parameter(
            "role",
            properties["role"],
            str,
            "clinician",
        ),
        _parameter(
            "attributes",
            properties["attributes"],
            Optional[Sequence[str]],
            None,
        ),
        _parameter(
            "consent_state",
            properties["consent_state"],
            str,
            "active",
        ),
        _parameter(
            "export_policy",
            properties["export_policy"],
            str,
            "metadata_only",
        ),
        _parameter(
            "first",
            properties["first"],
            int,
            20,
        ),
        _parameter(
            "after",
            properties["after"],
            Optional[str],
            None,
        ),
        _parameter(
            "fields",
            properties["fields"],
            Optional[Sequence[str]],
            None,
        ),
    )
    return _tool_spec(
        name=definition.tool_name,
        phi_class="phi_capable",
        title=definition.title,
        description=definition.description,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        network_egress=False,
        parameters=parameters,
        output_schema=journey_workflow_output_schema(definition),
    )


def _decision_tool_spec() -> ToolSpec:
    """Build the read-only fixed-option decision tool from its core schema."""

    request_contract = decision_request_schema()
    properties = request_contract["properties"]
    parameters = (
        _parameter("mode", properties["mode"], str),
        _parameter("input_text", properties["input_text"], str),
        _parameter("options", properties["options"], Sequence[str], ()),
        _parameter("namespace", properties["namespace"], str, "default"),
        _parameter("purpose", properties["purpose"], str, "care_review"),
        _parameter(
            "calibration_id",
            properties["calibration_id"],
            str,
            DEFAULT_CALIBRATION_ID,
        ),
        _parameter("timeout_ms", properties["timeout_ms"], int, 5000),
        _parameter(
            "schema_version",
            properties["schema_version"],
            Optional[str],
            None,
        ),
        _parameter(
            "compatibility_policy",
            properties["compatibility_policy"],
            str,
            DECISION_COMPATIBILITY_POLICY,
        ),
        _parameter("question_id", properties["question_id"], Optional[str], None),
        _parameter("instructions", properties["instructions"], Optional[str], None),
        _parameter(
            "option_descriptions",
            properties["option_descriptions"],
            Optional[Sequence[Optional[str]]],
            None,
        ),
        _parameter("levels", properties["levels"], Sequence[str], ()),
        _parameter(
            "questions",
            properties["questions"],
            Sequence[Mapping[str, Any]],
            (),
        ),
        _parameter("media", properties["media"], Sequence[Mapping[str, Any]], ()),
        _parameter("input_format", properties["input_format"], str, "text"),
        _parameter(
            "max_input_chars",
            properties["max_input_chars"],
            Optional[int],
            None,
        ),
    )
    spec = _tool_spec(
        name="openmed_decide",
        phi_class="phi_capable",
        title="Evaluate Fixed-Option Decision",
        description=(
            "Score bounded caller-supplied choices, or a named question set over "
            "one input, locally; apply calibrated abstention per question, and "
            "return an explicitly review-only decision result."
        ),
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        network_egress=False,
        parameters=parameters,
        output_schema=decision_result_schema(allow_not_recorded=False),
    )
    for metadata_key in ("$id", "$schema", "title"):
        request_contract.pop(metadata_key, None)
    return replace(
        spec,
        input_schema=request_contract,
        # The tool version follows its output: the receipted result document.
        version=DECISION_RESULT_SCHEMA_VERSION,
    )


TOOL_SPECS: tuple[ToolSpec, ...] = (
    *(
        _tool_spec(
            name=name,
            phi_class="phi_capable",
            title="Governed Workflow " + operation.replace("_", " ").title(),
            description=(
                "Observe service-custodied workflow metadata without approval "
                "tokens, reviewer claims or clinical values. "
                + (
                    "Request a human handoff with server-held, single-use consent; "
                    "this does not approve or execute an action."
                    if operation == "request_review"
                    else "This operation performs no writes."
                )
            ),
            read_only_hint=operation != "request_review",
            destructive_hint=False,
            idempotent_hint=operation != "request_review",
            network_egress=False,
            parameters=(
                _parameter("request", GOVERNED_MCP_REQUEST_SCHEMA, dict[str, Any]),
            ),
            output_schema=GOVERNED_MCP_RESULT_SCHEMA,
        )
        for name, operation in GOVERNED_MCP_OPERATIONS.items()
    ),
    _tool_spec(
        name="openmed_brief",
        phi_class="phi_capable",
        title="Build Guarded Clinical Brief",
        description="Build a local clinical brief from reviewed evidence; output requires human review.",
        read_only_hint=True,
        parameters=(
            _parameter("text", _schema("string", minLength=1, maxLength=16384), str),
            _parameter(
                "model",
                _schema("string", enum=["mlx", "extractive", "maple", "maple-preview"]),
                str,
                "mlx",
            ),
            _parameter(
                "profile",
                _schema(
                    "string",
                    enum=[
                        "bhc",
                        "brief_hospital_course",
                        "clinical_handoff",
                        "discharge_summary",
                        "problem_oriented",
                    ],
                ),
                str,
                "bhc",
            ),
            _parameter("review_id", _nullable("string"), Optional[str], None),
        ),
        output_schema=brief_response_schema(),
    ),
    _decision_tool_spec(),
    _tool_spec(
        name="openmed_analyze_text",
        phi_class="phi_capable",
        title="Analyze Clinical Text",
        description="Run OpenMed named-entity recognition on clinical text.",
        read_only_hint=True,
        parameters=(
            _TEXT_PARAMETER,
            _MODEL_NAME_PARAMETER,
            _CONFIDENCE_PARAMETER,
            _parameter("group_entities", _schema("boolean"), bool, False),
            _parameter(
                "aggregation_strategy",
                _nullable("string", enum=["average", "first", "max", "simple", None]),
                Optional[str],
                "simple",
            ),
            _parameter("sentence_detection", _schema("boolean"), bool, True),
            _parameter("sentence_language", _schema("string"), str, "en"),
            _parameter("sentence_clean", _schema("boolean"), bool, False),
            _parameter("use_fast_tokenizer", _schema("boolean"), bool, True),
            _KEEP_ALIVE_PARAMETER,
        ),
        output_schema=_PREDICTION_OUTPUT,
    ),
    _tool_spec(
        name="openmed_extract_pii",
        phi_class="phi_capable",
        title="Extract PII and PHI",
        description="Extract PII/PHI entities from clinical text.",
        read_only_hint=True,
        parameters=(
            _TEXT_PARAMETER,
            _PII_MODEL_NAME_PARAMETER,
            _PII_CONFIDENCE_PARAMETER,
            _parameter("use_smart_merging", _schema("boolean"), bool, True),
            _LANG_PARAMETER,
            _NORMALIZE_ACCENTS_PARAMETER,
            _KEEP_ALIVE_PARAMETER,
        ),
        output_schema=_PII_EXTRACTION_OUTPUT,
        # 2.0.0: results carry a required policy receipt (#5111).
        version="2.0.0",
    ),
    _tool_spec(
        name="openmed_deidentify",
        phi_class="phi_capable",
        title="De-identify Clinical Text",
        description="De-identify text by masking, removing, replacing, hashing, or shifting.",
        read_only_hint=True,
        parameters=(
            _TEXT_PARAMETER,
            _parameter(
                "method",
                _schema(
                    "string",
                    enum=["hash", "mask", "remove", "replace", "shift_dates"],
                ),
                str,
                "mask",
            ),
            _PII_MODEL_NAME_PARAMETER,
            _DEID_CONFIDENCE_PARAMETER,
            _parameter("keep_year", _schema("boolean"), bool, False),
            _parameter("shift_dates", _nullable("boolean"), Optional[bool], None),
            _parameter("date_shift_days", _nullable("integer"), Optional[int], None),
            _parameter("keep_mapping", _schema("boolean"), bool, False),
            _parameter("use_smart_merging", _schema("boolean"), bool, True),
            _LANG_PARAMETER,
            _NORMALIZE_ACCENTS_PARAMETER,
            _KEEP_ALIVE_PARAMETER,
        ),
        output_schema=_DEIDENTIFY_OUTPUT,
        # 2.0.0: results carry a required policy receipt (#5111).
        version="2.0.0",
    ),
    _tool_spec(
        name="openmed_list_models",
        phi_class="phi_free",
        title="List Available Models",
        description="List OpenMed model registry entries.",
        read_only_hint=True,
        parameters=(
            _parameter("category", _nullable("string"), Optional[str], None),
            _parameter("pii_language", _nullable("string"), Optional[str], None),
            _parameter("limit", _schema("integer", minimum=0), int, 50),
        ),
        output_schema=_LIST_MODELS_OUTPUT,
    ),
    _tool_spec(
        name="openmed_list_pii_languages",
        phi_class="phi_free",
        title="List PII Languages",
        description="List supported PII languages and default models.",
        read_only_hint=True,
        parameters=(),
        output_schema=_LIST_PII_LANGUAGES_OUTPUT,
    ),
    _tool_spec(
        name="openmed_loaded_models",
        phi_class="phi_free",
        title="List Loaded Models",
        description="Return currently loaded model resources.",
        read_only_hint=True,
        parameters=(),
        output_schema=_GENERIC_OBJECT_OUTPUT,
    ),
    _tool_spec(
        name="openmed_unload_model",
        phi_class="phi_capable",
        title="Unload Model",
        description="Unload one inactive model, or all inactive models.",
        read_only_hint=False,
        parameters=(
            _parameter("model_name", _nullable("string"), Optional[str], None),
            _parameter("all_models", _schema("boolean"), bool, False),
        ),
        output_schema=_GENERIC_OBJECT_OUTPUT,
    ),
    _tool_spec(
        name="openmed_run_workflow",
        phi_class="phi_capable",
        title="Run Clinical Workflow",
        description=(
            "Run a stateful multi-step OpenMed workflow with server-side "
            "intermediate handles and PHI-safe egress."
        ),
        read_only_hint=False,
        parameters=(
            _parameter("pipeline", _object(), dict[str, Any]),
            _parameter("session_id", _nullable("string"), Optional[str], None),
            _parameter("workflow_id", _nullable("string"), Optional[str], None),
        ),
        output_schema=_WORKFLOW_RESULT_OUTPUT,
    ),
    _tool_spec(
        name="openmed_ground",
        phi_class="phi_capable",
        version=SPAN_EVIDENCE_TOOL_VERSION,
        title="Ground Clinical Spans",
        description=(
            "Ground canonical OpenMedSpan artifacts to clinical coding systems."
        ),
        read_only_hint=True,
        network_egress=False,
        parameters=(
            _CLINICAL_SPANS_PARAMETER,
            _parameter(
                "vocabularies",
                _STRING_ARRAY_OR_NULL,
                Optional[list[str]],
                None,
                "Optional grounding vocabularies to constrain.",
            ),
            _parameter(
                "max_candidates",
                _schema("integer", minimum=1),
                int,
                5,
                "Maximum grounding candidates per span.",
            ),
            _parameter(
                "allow_external_llm",
                _schema("boolean"),
                bool,
                False,
                "Reserve privacy-gateway-mediated external LLM grounding.",
            ),
        ),
        output_schema=_GROUND_OUTPUT,
    ),
    _tool_spec(
        name="openmed_ground_concepts",
        phi_class="phi_capable",
        title="Ground Clinical Concepts",
        description=(
            "Ground clinical text or extracted entities with the public local-first "
            "terminology facade."
        ),
        read_only_hint=True,
        network_egress=True,
        parameters=(
            _parameter(
                "text",
                _nullable("string"),
                Optional[str],
                None,
                "Optional clinical text to ground.",
            ),
            _parameter(
                "entities",
                _OBJECT_ARRAY_OR_NULL,
                Optional[list[dict[str, Any]]],
                None,
                "Optional pre-extracted entity objects to ground.",
            ),
            _parameter(
                "systems",
                _STRING_ARRAY_OR_NULL,
                Optional[list[str]],
                None,
                "Optional terminology systems to constrain.",
            ),
            _parameter("lang", _schema("string"), str, "en"),
            _parameter(
                "top_k",
                _schema("integer", minimum=1, maximum=50),
                int,
                1,
            ),
            _parameter("offline", _schema("boolean"), bool, True),
        ),
        output_schema=_GROUNDING_FACADE_OUTPUT,
    ),
    _tool_spec(
        name="openmed_export_fhir",
        phi_class="phi_capable",
        version=SPAN_EVIDENCE_TOOL_VERSION,
        title="Export Clinical Spans to FHIR",
        description="Export canonical OpenMedSpan artifacts to a FHIR Bundle.",
        read_only_hint=True,
        parameters=(
            _CLINICAL_SPANS_PARAMETER,
            _parameter(
                "resources",
                _OBJECT_ARRAY_OR_NULL,
                Optional[list[dict[str, Any]]],
                None,
                "Optional prebuilt standalone FHIR resources.",
            ),
            _parameter("doc_id", _schema("string"), str, "workflow"),
            _parameter(
                "bundle_type",
                _schema("string", enum=["collection", "transaction", "batch"]),
                str,
                "collection",
            ),
        ),
        output_schema=_EXPORT_FHIR_OUTPUT,
    ),
    _tool_spec(
        name="openmed_risk_score",
        phi_class="phi_capable",
        version=SPAN_EVIDENCE_TOOL_VERSION,
        title="Score Clinical Re-identification Risk",
        description=(
            "Score residual re-identification risk over de-identified clinical "
            "artifacts."
        ),
        read_only_hint=True,
        parameters=(
            _CLINICAL_SPANS_PARAMETER,
            _parameter(
                "deidentified_text",
                _nullable("string"),
                Optional[str],
                None,
                "Optional de-identified text for residual-risk scoring.",
            ),
            _parameter(
                "records",
                _OBJECT_ARRAY_OR_NULL,
                Optional[list[dict[str, Any]]],
                None,
                "Optional structured records for residual-risk scoring.",
            ),
            _parameter(
                "quasi_identifiers",
                _STRING_ARRAY_OR_NULL,
                Optional[list[str]],
                None,
                "Optional quasi-identifier field names.",
            ),
        ),
        output_schema=_RISK_SCORE_OUTPUT,
    ),
    _tool_spec(
        name="openmed_clinical_pipeline",
        phi_class="phi_capable",
        version=SPAN_EVIDENCE_TOOL_VERSION,
        title="Plan Clinical Pipeline",
        description=(
            "Plan and validate declarative clinical stages without silently "
            "reordering them."
        ),
        read_only_hint=True,
        network_egress=True,
        parameters=(
            _CLINICAL_STAGES_PARAMETER,
            _parameter(
                "text",
                _nullable("string"),
                Optional[str],
                None,
                "Optional clinical text reserved for later pipeline execution.",
            ),
            _parameter(
                "spans",
                _SPAN_ARRAY_OR_NULL,
                Optional[list[dict[str, Any]]],
                None,
                "Optional canonical OpenMedSpan artifacts.",
            ),
            _parameter(
                "options",
                _nullable("object"),
                Optional[dict[str, Any]],
                None,
                "Execution options reserved for later pipeline handlers.",
            ),
            _parameter(
                "allow_external_llm",
                _schema("boolean"),
                bool,
                False,
                "Reserve external LLM routing through the privacy gateway.",
            ),
            _parameter("session_id", _nullable("string"), Optional[str], None),
            _parameter("workflow_id", _nullable("string"), Optional[str], None),
        ),
        output_schema=_CLINICAL_PIPELINE_OUTPUT,
    ),
    _tool_spec(
        name="openmed_fhir_bundle",
        phi_class="phi_capable",
        title="Assemble FHIR Bundle",
        description="Assemble FHIR resources into a R4 bundle. ",
        read_only_hint=True,
        destructive_hint=False,
        network_egress=False,
        parameters=(
            _parameter(
                "resources", _array(_FHIR_RESOURCE_SCHEMA), list[dict[str, Any]]
            ),
            _parameter("doc_id", _schema("string"), str, "openmed-document"),
            _parameter(
                "bundle_type",
                _schema(
                    "string",
                    enum=["transaction", "batch", "collection"],
                ),
                str,
                "transaction",
            ),
        ),
        output_schema=_FHIR_BUNDLE_OUTPUT,
    ),
    _tool_spec(
        name="openmed_risk_report",
        phi_class="phi_capable",
        title="Score Re-identification Risk",
        description="Reidentification risk for de-identified text",
        read_only_hint=True,
        destructive_hint=False,
        network_egress=False,
        parameters=(
            _parameter(
                "deidentified",
                {},
                Any,
            ),
            _parameter(
                "original",
                _nullable("object"),
                Optional[Any],
                None,
            ),
            _parameter(
                "aux",
                _nullable("object"),
                Optional[Any],
                None,
            ),
        ),
        output_schema=_RISK_REPORT_OUTPUT,
    ),
    _tool_spec(
        name="openmed_signed_audit_report",
        phi_class="phi_capable",
        title="Generate Signed Audit Report",
        description="Run deidentification with auditing set as True and return a signed audit report",
        read_only_hint=True,
        destructive_hint=False,
        network_egress=False,
        parameters=(
            _TEXT_PARAMETER,
            _parameter(
                "method",
                _schema(
                    "string",
                    enum=["hash", "mask", "remove", "replace", "shift_dates"],
                ),
                str,
                "mask",
            ),
            _PII_MODEL_NAME_PARAMETER,
            _DEID_CONFIDENCE_PARAMETER,
            _LANG_PARAMETER,
            _parameter(
                "signing_key",
                _nullable("string"),
                Optional[str],
                None,
            ),
            _parameter("key_id", _schema("string"), str, "release"),
            _KEEP_ALIVE_PARAMETER,
        ),
        output_schema=_SIGNED_AUDIT_REPORT_OUTPUT,
    ),
    _tool_spec(
        name="openmed_search_models",
        phi_class="phi_free",
        title="Search Available Models",
        description="Search OpenMed models from the canonical manifest by category, "
        "license, size and language.",
        read_only_hint=True,
        destructive_hint=False,
        network_egress=False,
        parameters=(
            _parameter(
                "category",
                _nullable("string"),
                Optional[str],
                None,
            ),
            _parameter(
                "language",
                _nullable("string"),
                Optional[str],
                None,
            ),
            _parameter(
                "max_size_mb",
                _nullable("number", minimum=0.0),
                Optional[float],
                None,
            ),
            _parameter(
                "license",
                _nullable("string"),
                Optional[str],
                None,
            ),
            _parameter("limit", _schema("integer", minimum=0), int, 50),
        ),
        output_schema=_LIST_MODELS_OUTPUT,
    ),
    *(
        _journey_workflow_tool_spec(definition)
        for definition in JOURNEY_WORKFLOW_DEFINITIONS
    ),
)

CLINICAL_WORKFLOW_NAME = "openmed_clinical_workflow"
CLINICAL_WORKFLOW_SPEC = WorkflowSpec(
    name=CLINICAL_WORKFLOW_NAME,
    # 2.0.0: span artifacts carry EvidenceRef locators (span schema version 2).
    version=SPAN_EVIDENCE_TOOL_VERSION,
    description=(
        "Local-first de-identification, clinical extraction, grounding, FHIR "
        "export, and residual-risk workflow with PHI-safe intermediate artifacts."
    ),
    prompt_name="openmed-clinical-workflow",
    resource_uri="openmed://clinical-workflow",
    fixture_uri="openmed://clinical-workflow/golden-agent-run",
    stage_order=("deidentify", *CLINICAL_STAGE_ORDER),
    tools=(
        "openmed_deidentify",
        "openmed_clinical_pipeline",
        "openmed_ground",
        "openmed_export_fhir",
        "openmed_risk_score",
    ),
    artifacts=(
        WorkflowArtifactSpec(
            name="deidentify",
            schema_id="openmed.deidentified_handoff.v1",
            schema=_DEIDENTIFIED_HANDOFF_OUTPUT,
            source_tool="openmed_deidentify",
        ),
        WorkflowArtifactSpec(
            name="detect",
            schema_id="openmed.clinical_artifact.detect.v2",
            schema=_DETECT_ARTIFACT_OUTPUT,
            source_tool="openmed_clinical_pipeline",
        ),
        WorkflowArtifactSpec(
            name="context",
            schema_id="openmed.clinical_artifact.context.v2",
            schema=_CONTEXT_ARTIFACT_OUTPUT,
            source_tool="openmed_clinical_pipeline",
        ),
        WorkflowArtifactSpec(
            name="sections",
            schema_id="openmed.clinical_artifact.sections.v2",
            schema=_SECTIONS_ARTIFACT_OUTPUT,
            source_tool="openmed_clinical_pipeline",
        ),
        WorkflowArtifactSpec(
            name="relations",
            schema_id="openmed.clinical_artifact.relations.v2",
            schema=_RELATIONS_ARTIFACT_OUTPUT,
            source_tool="openmed_clinical_pipeline",
        ),
        WorkflowArtifactSpec(
            name="ground",
            schema_id="openmed.ground.v2",
            schema=_GROUND_OUTPUT,
            source_tool="openmed_ground",
        ),
        WorkflowArtifactSpec(
            name="export",
            schema_id="openmed.export_fhir.v2",
            schema=_EXPORT_FHIR_OUTPUT,
            source_tool="openmed_export_fhir",
        ),
        WorkflowArtifactSpec(
            name="risk",
            schema_id="openmed.risk_score.v2",
            schema=_RISK_SCORE_OUTPUT,
            source_tool="openmed_risk_score",
        ),
    ),
)

TOOL_REGISTRY = ToolRegistry(
    TOOL_SPECS,
    workflows=(CLINICAL_WORKFLOW_SPEC,),
    plugin_loader=_default_plugin_tool_loader,
)

__all__ = [
    "CLINICAL_STAGE_ORDER",
    "CLINICAL_WORKFLOW_NAME",
    "CLINICAL_WORKFLOW_SPEC",
    "SPAN_EVIDENCE_TOOL_VERSION",
    "TOOL_REGISTRY",
    "TOOL_SPECS",
    "PluginTool",
    "ToolCompatibilityError",
    "ToolParameter",
    "ToolRegistry",
    "ToolSchemaValidationError",
    "ToolSpec",
    "WorkflowArtifactSpec",
    "WorkflowSpec",
    "check_tool_registry_compatibility",
    "discover_plugin_tools",
    "input_schema",
    "invoke_tool",
    "render_adapter_tool_definitions",
    "render_graph_orchestration_tool_definitions",
    "render_langchain_tool_definitions",
    "render_mcp_tool",
    "render_presidio_tool_definitions",
    "render_search_pipeline_tool_definitions",
    "render_tool_registry_document",
    "register_plugin_tools",
    "validate_registered_tool_input",
    "validate_registered_tool_output",
    "validate_registered_workflow_artifact",
    "validate_tool_input",
    "validate_tool_output",
]
