"""Model-provider declarations with a checked data-egress class.

Remote model calls used to be configured one endpoint at a time, and nothing
recorded where the data went. A :class:`ProviderSpec` names one provider, its
API shape, an endpoint reference, a credential-file reference and a required
egress class from a closed set:

* ``local_only``: an in-process runtime with no socket. It has no endpoint and
  no credential.
* ``loopback``: an endpoint on ``localhost`` or a loopback IP literal.
* ``private_network``: an endpoint that is a private-range IP literal.
* ``public_internet``: any other endpoint, including every hostname other than
  ``localhost``.

Egress claims are checked when a provider is declared, without DNS: hostnames
are never resolved, so only ``localhost`` and IP literals can prove a narrower
class. A declaration may claim a wider class than its endpoint needs, which only
makes later routing stricter, but never a narrower one. Link-local,
cloud-metadata, multicast, unspecified and reserved literals are refused
outright.

:class:`ProviderRegistry` holds the declared providers and denies lookups of
undeclared ids with ``provider_not_declared``. Diagnostics carry the provider
id, API shape, egress class and an endpoint origin digest only. Endpoint URLs
and credential paths stay out of ``repr``, safe dictionaries and errors, and
credential files are never opened here.

A declaration with ``"kind": "decision_server"`` declares a decision-model
server instead; :mod:`openmed.service.model_router.decision_providers` parses
and loads it.

Route resolution, budgets and shadowing build on these declarations in their
own modules.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Optional

from openmed.core.errors import ConfigurationError
from openmed.mcp.upstream_endpoint_policy import ResolvedAddressClass, classify_address
from openmed.service.egress import (
    EgressAdapter,
    EgressCredential,
    EgressDataClass,
    EgressDestinationError,
    EgressPurpose,
    EgressRequest,
    parse_destination,
)

PROVIDER_REASON_CODES: Final = frozenset(
    {
        "decision_endpoint_refused",
        "duplicate_provider",
        "egress_class_mismatch",
        "egress_class_not_permitted",
        "endpoint_address_not_permitted",
        "invalid_credential_file",
        "invalid_decision_provider",
        "invalid_endpoint",
        "invalid_provider",
        "invalid_provider_id",
        "local_only_has_credential",
        "local_only_has_endpoint",
        "missing_endpoint",
        "phi_requires_loopback",
        "provider_not_declared",
        "unknown_api_shape",
        "unknown_egress_class",
    }
)

_PROVIDER_ID_RE: Final = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_MAX_CREDENTIAL_FILE_LENGTH: Final = 4096
_FIELDS: Final = frozenset(
    {"provider_id", "api_shape", "egress_class", "endpoint", "credential_file"}
)
_REQUIRED_FIELDS: Final = frozenset({"provider_id", "api_shape", "egress_class"})
_REGISTRY_DIGEST_DOMAIN: Final = b"openmed.model_router.providers.v1\0"


class ApiShape(str, Enum):
    """Request and response shape a provider speaks."""

    OPENMED_LOCAL = "openmed_local"
    OPENAI_CHAT = "openai_chat"
    MESSAGES = "messages"
    SYSTEM_ONE = "system_one"
    OPENAI_DECISIONS = "openai_decisions"


class EgressClass(str, Enum):
    """Where data sent to a provider can go, from narrowest to widest."""

    LOCAL_ONLY = "local_only"
    LOOPBACK = "loopback"
    PRIVATE_NETWORK = "private_network"
    PUBLIC_INTERNET = "public_internet"


_EGRESS_ORDER: Final = {egress: rank for rank, egress in enumerate(EgressClass)}
_ADDRESS_EGRESS: Final = {
    ResolvedAddressClass.LOOPBACK: EgressClass.LOOPBACK,
    ResolvedAddressClass.PRIVATE: EgressClass.PRIVATE_NETWORK,
    ResolvedAddressClass.PUBLIC: EgressClass.PUBLIC_INTERNET,
}
# Credential class each API shape forwards when a credential file is set.
_SHAPE_CREDENTIAL: Final = {
    ApiShape.OPENMED_LOCAL: EgressCredential.BEARER,
    ApiShape.OPENAI_CHAT: EgressCredential.BEARER,
    ApiShape.MESSAGES: EgressCredential.HEADER,
    ApiShape.SYSTEM_ONE: EgressCredential.BEARER,
    ApiShape.OPENAI_DECISIONS: EgressCredential.BEARER,
}
_DECISION_PROVIDER_KIND: Final = "decision_server"


class ModelProviderError(ConfigurationError):
    """Raised when a provider declaration or lookup is refused.

    The message and details carry only a controlled reason code; provider ids,
    endpoints and credential paths are never attached.
    """

    def __init__(self, reason_code: str) -> None:
        safe_reason = (
            reason_code if reason_code in PROVIDER_REASON_CODES else "invalid_provider"
        )
        super().__init__(
            f"Model provider refused: {safe_reason}",
            details={"reason_code": safe_reason},
        )
        self.reason_code = safe_reason

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (type(self), (self.reason_code,))


@dataclass(frozen=True)
class ProviderSpec:
    """One declared model provider.

    Attributes:
        provider_id: Stable lower-case id that routes refer to.
        api_shape: API shape the provider speaks.
        egress_class: Declared egress class, checked against ``endpoint``.
        endpoint: Absolute ``http``, ``https``, ``grpc`` or ``grpcs`` URL;
            ``None`` for ``local_only`` providers. Never shown in ``repr``.
        credential_file: Path of the file holding the provider credential, or
            ``None``. It is a reference only: this module never opens it, and
            it is never shown in ``repr``.

    Raises:
        ModelProviderError: If a field is invalid or the endpoint does not
            support the declared egress class.
    """

    provider_id: str
    api_shape: ApiShape
    egress_class: EgressClass
    endpoint: Optional[str] = field(default=None, repr=False)
    credential_file: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.provider_id, str)
            or _PROVIDER_ID_RE.fullmatch(self.provider_id) is None
        ):
            raise ModelProviderError("invalid_provider_id")
        object.__setattr__(
            self, "api_shape", _enum(ApiShape, self.api_shape, "unknown_api_shape")
        )
        egress_class = _enum(EgressClass, self.egress_class, "unknown_egress_class")
        object.__setattr__(self, "egress_class", egress_class)
        _check_credential_file(self.credential_file)
        if egress_class is EgressClass.LOCAL_ONLY:
            if self.endpoint is not None:
                raise ModelProviderError("local_only_has_endpoint")
            if self.credential_file is not None:
                raise ModelProviderError("local_only_has_credential")
            return
        if self.endpoint is None:
            raise ModelProviderError("missing_endpoint")
        observed = _endpoint_egress_class(self.endpoint)
        if _EGRESS_ORDER[observed] > _EGRESS_ORDER[egress_class]:
            raise ModelProviderError("egress_class_mismatch")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ProviderSpec":
        """Build a provider from its JSON object form.

        Args:
            value: Mapping with ``provider_id``, ``api_shape`` and
                ``egress_class``, and optionally ``endpoint`` and
                ``credential_file``. Unknown fields are refused. A mapping
                with ``"kind": "decision_server"`` is parsed by
                :meth:`~openmed.service.model_router.decision_providers.DecisionProviderSpec.from_mapping`.

        Returns:
            The validated provider.

        Raises:
            ModelProviderError: If the mapping has unknown fields or an
                invalid declaration.
        """

        if cls is ProviderSpec and isinstance(value, Mapping) and "kind" in value:
            if value["kind"] != _DECISION_PROVIDER_KIND:
                raise ModelProviderError("invalid_provider")
            from openmed.service.model_router.decision_providers import (
                DecisionProviderSpec,
            )

            return DecisionProviderSpec.from_mapping(value)
        if not isinstance(value, Mapping) or not set(value) <= _FIELDS:
            raise ModelProviderError("invalid_provider")
        if "egress_class" not in value:
            raise ModelProviderError("unknown_egress_class")
        if not _REQUIRED_FIELDS <= set(value):
            raise ModelProviderError("invalid_provider")
        return cls(
            provider_id=value["provider_id"],
            api_shape=value["api_shape"],
            egress_class=value["egress_class"],
            endpoint=value.get("endpoint"),
            credential_file=value.get("credential_file"),
        )

    @property
    def endpoint_digest(self) -> Optional[str]:
        """Return the digest of the endpoint origin, or ``None`` without one."""

        if self.endpoint is None:
            return None
        return "sha256:" + parse_destination(self.endpoint).digest

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a value-free view: no URL and no credential path.

        Returns:
            Provider id, API shape, egress class, endpoint origin digest and
            whether a credential file is configured (``"file"`` or ``"none"``).
        """

        return {
            "provider_id": self.provider_id,
            "api_shape": self.api_shape.value,
            "egress_class": self.egress_class.value,
            "endpoint_digest": self.endpoint_digest,
            "credential": "file" if self.credential_file is not None else "none",
        }

    def to_capability_entry(self) -> dict[str, str]:
        """Return the provider as a capability-descriptor style entry.

        The entry follows the descriptor's value-free conventions: a ``name``
        and closed-vocabulary fields, with no endpoint, digest or credential.

        Returns:
            ``name``, ``api_shape`` and ``egress_class``.
        """

        return {
            "name": self.provider_id,
            "api_shape": self.api_shape.value,
            "egress_class": self.egress_class.value,
        }

    def to_egress_request(
        self,
        *,
        operation_id: str = "",
        body_bytes: int = 0,
        timeout_seconds: Optional[float] = None,
        attempt: int = 1,
    ) -> Optional[EgressRequest]:
        """Project a call to this provider onto an egress-policy request.

        Model calls carry redacted text through the privacy gateway, so the
        request uses the ``privacy_gateway`` adapter and purpose with the
        ``deidentified_text`` data class. The credential class follows the API
        shape when a credential file is configured.

        Args:
            operation_id: Opaque logical-operation id for receipts.
            body_bytes: Serialized request-body size, when known.
            timeout_seconds: Per-request deadline the caller will apply.
            attempt: Attempt number within the operation.

        Returns:
            The request for :meth:`openmed.service.egress.EgressPolicy.authorize`,
            or ``None`` for a ``local_only`` provider, which opens no socket.
        """

        if self.endpoint is None:
            return None
        credential = (
            _SHAPE_CREDENTIAL[self.api_shape]
            if self.credential_file is not None
            else EgressCredential.NONE
        )
        return EgressRequest(
            adapter=EgressAdapter.PRIVACY_GATEWAY.value,
            purpose=EgressPurpose.PRIVACY_GATEWAY.value,
            destination=self.endpoint,
            data_class=EgressDataClass.DEIDENTIFIED_TEXT.value,
            credential=credential.value,
            body_bytes=body_bytes,
            timeout_seconds=timeout_seconds,
            operation_id=operation_id,
            attempt=attempt,
        )


class ProviderRegistry:
    """The declared providers, looked up by id with deny-by-default.

    Args:
        providers: Provider declarations; ids must be unique.

    Raises:
        ModelProviderError: With ``duplicate_provider`` when two declarations
            share an id.
    """

    def __init__(self, providers: Iterable[ProviderSpec]) -> None:
        by_id: dict[str, ProviderSpec] = {}
        for provider in providers:
            if not isinstance(provider, ProviderSpec):
                raise ModelProviderError("invalid_provider")
            if provider.provider_id in by_id:
                raise ModelProviderError("duplicate_provider")
            by_id[provider.provider_id] = provider
        self._providers = dict(sorted(by_id.items()))

    @classmethod
    def from_declarations(
        cls, declarations: Iterable[Mapping[str, Any]]
    ) -> "ProviderRegistry":
        """Build a registry from provider mappings in their JSON object form.

        Args:
            declarations: Mappings accepted by :meth:`ProviderSpec.from_mapping`.

        Returns:
            The validated registry.
        """

        return cls(ProviderSpec.from_mapping(value) for value in declarations)

    @property
    def providers(self) -> tuple[ProviderSpec, ...]:
        """Return the declared providers sorted by id."""

        return tuple(self._providers.values())

    def get(self, provider_id: str) -> ProviderSpec:
        """Return a declared provider.

        Args:
            provider_id: Id a route or caller refers to.

        Returns:
            The provider declaration.

        Raises:
            ModelProviderError: With ``provider_not_declared`` for any id that
                was not declared.
        """

        provider = self._providers.get(provider_id)
        if provider is None:
            raise ModelProviderError("provider_not_declared")
        return provider

    def capability_entries(self) -> list[dict[str, str]]:
        """Return every provider's capability entry, sorted by id."""

        return [provider.to_capability_entry() for provider in self.providers]

    def to_safe_dict(self) -> dict[str, Any]:
        """Return value-free provider views and a digest over them.

        Returns:
            ``providers`` sorted by id and a ``digest`` that is equal for two
            registries exactly when their safe views are equal.
        """

        providers = [provider.to_safe_dict() for provider in self.providers]
        canonical = json.dumps(providers, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            _REGISTRY_DIGEST_DOMAIN + canonical.encode("utf-8")
        ).hexdigest()
        return {"providers": providers, "digest": "sha256:" + digest}


def _check_credential_file(value: Any) -> None:
    if value is not None and (
        not isinstance(value, str)
        or not value
        or len(value) > _MAX_CREDENTIAL_FILE_LENGTH
        or "\0" in value
    ):
        raise ModelProviderError("invalid_credential_file")


def _enum(enum_type: type[Enum], value: Any, reason_code: str) -> Any:
    try:
        return enum_type(value)
    except ValueError:
        raise ModelProviderError(reason_code) from None


def _endpoint_egress_class(endpoint: Any) -> EgressClass:
    try:
        destination = parse_destination(endpoint)
    except EgressDestinationError:
        raise ModelProviderError("invalid_endpoint") from None
    if destination.address is None:
        if destination.host == "localhost":
            return EgressClass.LOOPBACK
        return EgressClass.PUBLIC_INTERNET
    egress = _ADDRESS_EGRESS.get(classify_address(destination.address))
    if egress is None:
        raise ModelProviderError("endpoint_address_not_permitted")
    return egress


__all__ = [
    "PROVIDER_REASON_CODES",
    "ApiShape",
    "EgressClass",
    "ModelProviderError",
    "ProviderRegistry",
    "ProviderSpec",
]
