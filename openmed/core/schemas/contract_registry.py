"""Registry of public schema contracts with owner, version and stability.

Every public OpenMed schema, whether it ships as a packaged ``*.schema.json``
file or is emitted from Python code, can be registered here once as a
:class:`SchemaContract`. A contract names the schema's ``$id``, its stable
catalog name, the owning team, a stability level, the version records declare
(``declared_version``) and that version normalised to semver (``version``),
where the schema comes from, and any earlier ``$id`` values that still resolve
to it (``legacy_ids``).

The registry is a bridge for two platform-contract items that are not settled
yet: one registry for every public schema, and one ``$id`` host with a semver
``schema_version``. It never renames a released ``$id``. When an identifier
form changes, the new form becomes ``schema_id`` and the released one moves to
``legacy_ids``, so both keep resolving.

Built-in registrations load lazily on first use of
:func:`default_schema_contract_registry`. The registry is standard-library
only, reads no network resource and holds no record content. Errors carry a
controlled reason code and, when it passed validation, the contract name.

Example:
    >>> registry = SchemaContractRegistry()
    >>> contract = registry.register(
    ...     SchemaContract(
    ...         name="example_note",
    ...         schema_id="urn:openmed:example:example_note:v1",
    ...         owner="example-team",
    ...         stability="experimental",
    ...         declared_version="openmed.example_note.v1",
    ...         kind="code",
    ...         source="example.module:build_example_note_schema",
    ...     )
    ... )
    >>> contract.version
    '1.0.0'
    >>> registry.resolve("urn:openmed:example:example_note:v1").name
    'example_note'
"""

from __future__ import annotations

import importlib
import re
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from openmed.core.errors import ConfigurationError

SCHEMA_CONTRACT_REGISTRY_VERSION: Final = "1.0.0"
"""Version of the document produced by :meth:`SchemaContractRegistry.to_dict`."""

STABILITY_LEVELS: Final = ("stable", "experimental", "deprecated")
"""Stability levels a contract can declare."""

CONTRACT_KINDS: Final = ("code", "file")
"""``code`` contracts are built by a Python callable; ``file`` contracts are
packaged ``*.schema.json`` files."""

SCHEMA_ID_HOSTS: Final = ("openmed.life", "openmed.dev")
"""Hosts an ``https`` schema id may use. ``openmed.life`` is the served host."""

SCHEMA_ID_URN_PREFIX: Final = "urn:openmed:"
"""Prefix of the ``urn`` schema ids emitted by code catalogs."""

CONTRACT_REASONS: Final = (
    "declared_version_mismatch",
    "duplicate_id",
    "duplicate_name",
    "invalid_contract",
    "invalid_id",
    "invalid_version",
    "load_failed",
    "schema_id_mismatch",
    "unknown_schema",
)
"""Controlled reason codes carried by :class:`SchemaContractError` and
:class:`ContractFinding`."""

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_OWNER_RE = re.compile(r"^[a-z][a-z0-9]{0,31}(?:-[a-z0-9]{1,31}){0,3}$")
_URN_RE = re.compile(r"^urn:openmed:[a-z0-9_]+(?::[A-Za-z0-9_.-]+)+$")
_HTTPS_RE = re.compile(
    r"^https://(?P<host>[a-z0-9.-]+)/schemas/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$"
)
_MAX_ID_LENGTH: Final = 256
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_INTEGER_RE = re.compile(r"^(?:0|[1-9]\d{0,8})$")
_LABEL_VERSION_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,95}\.v(0|[1-9]\d{0,3})$")
_PYTHON_SOURCE_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
_FILE_SOURCE_RE = re.compile(r"^openmed(?:/[A-Za-z0-9_.-]+)+\.schema\.json$")
_BUILTIN_REGISTRATIONS: tuple[str, ...] = (
    "openmed.training.private_training_schemas",
    "openmed.service.model_router.schema",
    "openmed.core.schemas.packaged_contracts",
)


class SchemaContractError(ConfigurationError):
    """A schema contract was rejected, or a lookup found no contract.

    Attributes:
        reason: Controlled reason code from :data:`CONTRACT_REASONS`.
        name: Contract name, only when it passed validation.
    """

    code = "schema_contract_error"

    def __init__(self, reason: str, *, name: str | None = None) -> None:
        self.reason = reason
        self.name = name
        where = f": {name}" if name is not None else ""
        super().__init__(
            f"schema contract rejected ({reason}){where}",
            details={"reason": reason, "name": name},
        )


def normalize_schema_version(value: int | str) -> str:
    """Normalise a declared schema version to a semver string.

    Integers ``N`` and integer strings such as ``"2"`` become ``N.0.0``,
    semver strings are kept, and versioned labels ending in ``.vN`` (for
    example ``openmed.training.federated_round.v1``) become ``N.0.0``.

    Args:
        value: The version a schema declares for its records.

    Returns:
        The semver form of ``value``.

    Raises:
        SchemaContractError: With reason ``invalid_version`` when ``value``
            has none of the accepted forms.
    """

    if type(value) is int and value >= 0:
        return f"{value}.0.0"
    if type(value) is str:
        if _SEMVER_RE.fullmatch(value):
            return value
        if _INTEGER_RE.fullmatch(value):
            return f"{value}.0.0"
        match = _LABEL_VERSION_RE.fullmatch(value)
        if match:
            return f"{match.group(1)}.0.0"
    raise SchemaContractError("invalid_version")


@dataclass(frozen=True, slots=True)
class SchemaContract:
    """One public schema with its owner, versions, stability and source.

    Attributes:
        name: Stable catalog name, unique in a registry.
        schema_id: The ``$id`` the schema declares today.
        owner: Owning team, for example ``private-learning``.
        stability: One of :data:`STABILITY_LEVELS`.
        declared_version: The version records declare in ``schema_version``.
        kind: One of :data:`CONTRACT_KINDS`.
        source: ``module:callable`` for ``code`` contracts, or the package
            path of the schema file for ``file`` contracts.
        version: ``declared_version`` normalised to semver. Defaults to
            :func:`normalize_schema_version` of ``declared_version``. A
            ``vN`` label may record a higher minor or patch, but never another
            major; a semver ``declared_version`` must match exactly.
        legacy_ids: Earlier ``$id`` values that still resolve to this
            contract. Released ids are moved here instead of being renamed.
    """

    name: str
    schema_id: str
    owner: str
    stability: str
    declared_version: str
    kind: str
    source: str
    version: str = ""
    legacy_ids: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        name = self.name if _valid_name(self.name) else None
        if name is None:
            raise SchemaContractError("invalid_contract")
        if not _valid_id(self.schema_id):
            raise SchemaContractError("invalid_id", name=name)
        legacy = self.legacy_ids
        if not isinstance(legacy, tuple) or not all(_valid_id(item) for item in legacy):
            raise SchemaContractError("invalid_id", name=name)
        if len(set(legacy)) != len(legacy) or self.schema_id in legacy:
            raise SchemaContractError("duplicate_id", name=name)
        if (
            type(self.owner) is not str
            or _OWNER_RE.fullmatch(self.owner) is None
            or self.stability not in STABILITY_LEVELS
            or self.kind not in CONTRACT_KINDS
            or not _valid_source(self.kind, self.source)
        ):
            raise SchemaContractError("invalid_contract", name=name)
        if type(self.declared_version) is not str:
            raise SchemaContractError("invalid_version", name=name)
        try:
            normalised = normalize_schema_version(self.declared_version)
        except SchemaContractError:
            raise SchemaContractError("invalid_version", name=name) from None
        version = self.version or normalised
        if type(version) is not str or _SEMVER_RE.fullmatch(version) is None:
            raise SchemaContractError("invalid_version", name=name)
        exact = _SEMVER_RE.fullmatch(self.declared_version) is not None
        if (exact and version != normalised) or (
            version.split(".")[0] != normalised.split(".")[0]
        ):
            raise SchemaContractError("invalid_version", name=name)
        object.__setattr__(self, "version", version)

    @property
    def ids(self) -> tuple[str, ...]:
        """Return ``schema_id`` followed by every legacy id."""

        return (self.schema_id, *self.legacy_ids)

    def load_schema(self) -> dict[str, Any]:
        """Build or load the schema document this contract describes.

        ``code`` contracts import their module and call the builder;
        ``file`` contracts read the packaged file through
        :mod:`importlib.resources`. Neither makes a network request.

        Returns:
            The parsed schema document.

        Raises:
            SchemaContractError: With reason ``load_failed`` when the source
                cannot be imported, called or read, or does not return a
                mapping.
        """

        try:
            if self.kind == "code":
                module_name, attribute = self.source.split(":", 1)
                builder = getattr(importlib.import_module(module_name), attribute)
                schema = builder()
            else:
                from openmed.core.schemas.span import load_packaged_schema

                schema = load_packaged_schema(self.source)
        except Exception:
            raise SchemaContractError("load_failed", name=self.name) from None
        if not isinstance(schema, Mapping):
            raise SchemaContractError("load_failed", name=self.name)
        return dict(schema)

    def to_dict(self) -> dict[str, Any]:
        """Return the contract as a JSON-ready mapping.

        Returns:
            Name, ids, owner, stability, versions, kind and source.
        """

        return {
            "name": self.name,
            "schema_id": self.schema_id,
            "legacy_ids": list(self.legacy_ids),
            "owner": self.owner,
            "stability": self.stability,
            "version": self.version,
            "declared_version": self.declared_version,
            "kind": self.kind,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class ContractFinding:
    """A value-free disagreement between a contract and its schema.

    Attributes:
        name: Contract name.
        reason: ``load_failed``, ``schema_id_mismatch`` or
            ``declared_version_mismatch``.
    """

    name: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Return the finding as a JSON-ready mapping."""

        return {"name": self.name, "reason": self.reason}


class SchemaContractRegistry:
    """Thread-safe registry of public schema contracts.

    Most callers use :func:`default_schema_contract_registry`. Tests and
    embedders can build an isolated registry instead.
    """

    def __init__(self) -> None:
        """Create an empty registry."""

        self._lock = threading.RLock()
        self._by_name: dict[str, SchemaContract] = {}
        self._by_id: dict[str, SchemaContract] = {}

    def register(self, contract: SchemaContract) -> SchemaContract:
        """Register one contract.

        Args:
            contract: The contract to add.

        Returns:
            The registered contract.

        Raises:
            SchemaContractError: With reason ``invalid_contract`` for a
                non-contract, ``duplicate_name`` when the name is taken, or
                ``duplicate_id`` when its ``schema_id`` or a legacy id is
                already registered under any contract.
        """

        if type(contract) is not SchemaContract:
            raise SchemaContractError("invalid_contract")
        with self._lock:
            if contract.name in self._by_name:
                raise SchemaContractError("duplicate_name", name=contract.name)
            if any(item in self._by_id for item in contract.ids):
                raise SchemaContractError("duplicate_id", name=contract.name)
            self._by_name[contract.name] = contract
            for item in contract.ids:
                self._by_id[item] = contract
        return contract

    def resolve(self, schema_id: str) -> SchemaContract:
        """Return the contract registered for a current or legacy ``$id``.

        Args:
            schema_id: A ``schema_id`` or one of its ``legacy_ids``.

        Returns:
            The matching contract.

        Raises:
            SchemaContractError: With reason ``unknown_schema``.
        """

        with self._lock:
            contract = self._by_id.get(schema_id) if type(schema_id) is str else None
        if contract is None:
            raise SchemaContractError("unknown_schema")
        return contract

    def contract(self, name: str) -> SchemaContract:
        """Return the contract registered under a catalog name.

        Args:
            name: Contract name.

        Returns:
            The matching contract.

        Raises:
            SchemaContractError: With reason ``unknown_schema``.
        """

        with self._lock:
            contract = self._by_name.get(name) if type(name) is str else None
        if contract is None:
            raise SchemaContractError("unknown_schema")
        return contract

    def contracts(self, *, owner: str | None = None) -> tuple[SchemaContract, ...]:
        """Return registered contracts sorted by name.

        Args:
            owner: Return only contracts of this owner.

        Returns:
            The matching contracts.
        """

        with self._lock:
            items = sorted(self._by_name.values(), key=lambda item: item.name)
        if owner is None:
            return tuple(items)
        return tuple(item for item in items if item.owner == owner)

    def owners(self) -> tuple[str, ...]:
        """Return the sorted set of owners with at least one contract."""

        return tuple(sorted({item.owner for item in self.contracts()}))

    def check(self) -> tuple[ContractFinding, ...]:
        """Check every contract against the schema it describes.

        Each schema is built or loaded, and its ``$id`` and declared
        ``schema_version`` (see :func:`openmed.core.schemas.schema_version_of`)
        are compared with the contract.

        Returns:
            One finding per disagreeing contract, sorted by name; empty when
            the registry and its schemas agree.
        """

        from openmed.core.schemas.span import schema_version_of

        findings: list[ContractFinding] = []
        for contract in self.contracts():
            try:
                schema = contract.load_schema()
            except SchemaContractError:
                findings.append(ContractFinding(contract.name, "load_failed"))
                continue
            if schema.get("$id") != contract.schema_id:
                findings.append(ContractFinding(contract.name, "schema_id_mismatch"))
                continue
            declared = schema_version_of(schema)
            if declared is None or str(declared) != contract.declared_version:
                findings.append(
                    ContractFinding(contract.name, "declared_version_mismatch")
                )
        return tuple(findings)

    def to_dict(self) -> dict[str, Any]:
        """Return the registry as a value-free JSON-ready document.

        Returns:
            The document version, every contract sorted by name, and counts
            by owner and stability.
        """

        contracts = self.contracts()
        by_owner: dict[str, int] = {}
        by_stability: dict[str, int] = {level: 0 for level in STABILITY_LEVELS}
        for contract in contracts:
            by_owner[contract.owner] = by_owner.get(contract.owner, 0) + 1
            by_stability[contract.stability] += 1
        return {
            "schema_version": SCHEMA_CONTRACT_REGISTRY_VERSION,
            "contracts": [contract.to_dict() for contract in contracts],
            "summary": {
                "total": len(contracts),
                "by_owner": dict(sorted(by_owner.items())),
                "by_stability": by_stability,
            },
        }

    def __iter__(self) -> Iterator[SchemaContract]:
        """Iterate over contracts sorted by name."""

        return iter(self.contracts())

    def __len__(self) -> int:
        """Return the number of registered contracts."""

        with self._lock:
            return len(self._by_name)


ContractRegistration = Callable[[SchemaContractRegistry], None]
"""A ``register_schema_contracts`` function exported by a built-in module."""

_DEFAULT_REGISTRY: SchemaContractRegistry | None = None
_DEFAULT_LOCK = threading.Lock()


def default_schema_contract_registry() -> SchemaContractRegistry:
    """Return the process-wide registry with the built-in contracts loaded.

    Built-in modules are imported on first use and each module's
    ``register_schema_contracts(registry)`` adds its contracts. Today the
    built-ins are the private-training catalog
    (``openmed.training.private_training_schemas``), the model route-table
    format (``openmed.service.model_router.schema``) and the packaged schema
    files listed in ``openmed.core.schemas.packaged_contracts``.

    Returns:
        The shared registry.
    """

    global _DEFAULT_REGISTRY
    with _DEFAULT_LOCK:
        if _DEFAULT_REGISTRY is None:
            registry = SchemaContractRegistry()
            for module_name in _BUILTIN_REGISTRATIONS:
                module = importlib.import_module(module_name)
                module.register_schema_contracts(registry)
            _DEFAULT_REGISTRY = registry
        return _DEFAULT_REGISTRY


def resolve_schema_contract(
    schema_id: str,
    *,
    registry: SchemaContractRegistry | None = None,
) -> SchemaContract:
    """Resolve a current or legacy ``$id`` in the default or a given registry.

    Args:
        schema_id: A ``schema_id`` or legacy id.
        registry: Registry to use instead of the default one.

    Returns:
        The matching contract.

    Raises:
        SchemaContractError: With reason ``unknown_schema``.
    """

    return (registry or default_schema_contract_registry()).resolve(schema_id)


def _valid_name(value: Any) -> bool:
    return type(value) is str and _NAME_RE.fullmatch(value) is not None


def _valid_id(value: Any) -> bool:
    if type(value) is not str or len(value) > _MAX_ID_LENGTH:
        return False
    if value.startswith(SCHEMA_ID_URN_PREFIX):
        return _URN_RE.fullmatch(value) is not None
    match = _HTTPS_RE.fullmatch(value)
    return match is not None and match.group("host") in SCHEMA_ID_HOSTS


def _valid_source(kind: str, source: Any) -> bool:
    if type(source) is not str:
        return False
    pattern = _PYTHON_SOURCE_RE if kind == "code" else _FILE_SOURCE_RE
    return pattern.fullmatch(source) is not None and ".." not in source


__all__ = [
    "CONTRACT_KINDS",
    "CONTRACT_REASONS",
    "SCHEMA_CONTRACT_REGISTRY_VERSION",
    "SCHEMA_ID_HOSTS",
    "SCHEMA_ID_URN_PREFIX",
    "STABILITY_LEVELS",
    "ContractFinding",
    "ContractRegistration",
    "SchemaContract",
    "SchemaContractError",
    "SchemaContractRegistry",
    "default_schema_contract_registry",
    "normalize_schema_version",
    "resolve_schema_contract",
]
