"""Compatibility and schema-migration matrix for experimental private learning.

Air-gapped clients and coordinators cannot ask each other what a record means.
:class:`FederatedCompatibilityMatrix` writes the answer down: the protocol
versions, record schema families and versions, training runtimes, adapter
formats and update precisions, cryptographic primitives and privacy
accountants this build supports, plus every declared migration between schema
versions and the major-version decision that authorised it. The matrix is
frozen, serializes to canonical JSON, and is identified by a ``sha256:``
digest, so two installations can compare matrices before they exchange
anything.

Each schema version pins its top-level field set and a structural digest of
the live validator. :func:`detect_schema_drift` recomputes those digests, so a
schema whose structure changes without a new version fails instead of being
read under the old label. Migration edges are registered in the stored-record
migration registry (:mod:`openmed.core.record_migrations`); this module adds
no second migration mechanism. OpenMed 4.2 is the first private-learning
release with these records, so every family is at one version and the default
matrix declares no migration edges.

The checks never read tensors, examples or model weights. Unknown or unsafe
combinations fail with stable reason codes from
:data:`FEDERATED_COMPATIBILITY_REASON_CODES`, and reports and errors carry
codes, known version labels and digests only, never submitted values. See
``docs/training/federated-compatibility-matrix.md``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, NoReturn, TypeVar

from openmed.core.errors import LegacyRootedError
from openmed.core.record_migrations import (
    MigrationEdge,
    Migrator,
    MigratorRegistry,
    RecordMigrationRefused,
    RecordMigrationResult,
    record_digest,
)
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedTrainingBackend,
)
from openmed.training.federated.protocol import (
    FEDERATED_CRYPTOGRAPHIC_PRIMITIVES,
    FEDERATED_PROTOCOL_VERSION,
    FederatedCryptographicPrimitive,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated_update_metadata import (
    FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_COMPATIBILITY_MATRIX_SCHEMA_VERSION: Final = (
    "openmed.training.federated.compatibility_matrix.v1"
)
RDP_ACCOUNTANT_SCHEMA_VERSION: Final = "openmed.training.federated.rdp_accountant.v1"
"""Ledger schema of the Renyi accountant planned in issue #2826."""

PROTOCOL_DECISION_SUBJECT: Final = "protocol"
"""Decision subject used for protocol-version changes."""

FEDERATED_COMPATIBILITY_REASON_CODES: Final = frozenset(
    {
        # Matrix construction and parsing.
        "invalid_fields",
        "invalid_json",
        "unsupported_schema",
        "invalid_matrix",
        "missing_major_version_decision",
        "unreachable_version",
        # Artifact import.
        "invalid_record",
        "unknown_family",
        "unknown_version",
        "field_set_mismatch",
        "migration_required",
        # Enrollment.
        "unsupported_schema_version",
        "unsupported_protocol_version",
        "profile_mismatch",
        "profile_disallows_mechanism",
        "privacy_limits_not_allowed",
        "privacy_limits_not_met",
        "cryptographic_profile_mismatch",
        "unsupported_adapter_format",
        "unsupported_runtime_combination",
        "privacy_accountant_required",
        "unsupported_privacy_accountant",
        # Migration.
        "migration_not_declared",
        "missing_migrator",
        "migration_refused",
        # Matrix negotiation.
        "no_common_protocol_version",
        "no_common_family_version",
        "family_structure_mismatch",
        # Drift between a matrix and the live validators.
        "schema_drift",
    }
)
"""Closed set of stable reason codes."""

_DOMAIN: Final = b"openmed.training.federated.compatibility_matrix.v1\0"
_STRUCTURE_DOMAIN: Final = b"openmed.training.federated.schema_structure.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_NAME: Final = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_LABEL: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}\Z")
_FIELD: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_PROTOCOL_VERSION: Final = re.compile(r"v([1-9][0-9]{0,3})\Z")
_MODULE: Final = re.compile(r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*\Z")
_FIXTURE: Final = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}(?:/[A-Za-z0-9][A-Za-z0-9_.+-]{0,63})*\Z"
)
_MAX_JSON_CHARACTERS: Final = 256 * 1024
_MAX_ITEMS: Final = 256
_UPDATE_DTYPES: Final = frozenset({"float16", "bfloat16", "float32", "float64"})

_MATRIX_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_versions",
        "families",
        "runtimes",
        "cryptographic_primitives",
        "accountants",
        "migrations",
        "decisions",
    }
)
_FAMILY_FIELDS: Final = frozenset(
    {"name", "module", "role", "stability", "version_field", "versions"}
)
_VERSION_FIELDS: Final = frozenset({"version", "fields", "structure_digest"})
_RUNTIME_FIELDS: Final = frozenset({"backend", "adapter_formats", "update_dtypes"})
_PRIMITIVE_FIELDS: Final = frozenset(
    {"mechanism", "implementation", "requirement", "license"}
)
_ACCOUNTANT_FIELDS: Final = frozenset({"schema_version", "mechanisms"})
_MIGRATION_FIELDS: Final = frozenset(
    {"family", "from_version", "to_version", "lossless", "reversible", "fixture"}
)
_DECISION_FIELDS: Final = frozenset(
    {"subject", "from_version", "to_version", "decision_ref"}
)


class FederatedCompatibilityError(ValueError, LegacyRootedError):
    """Raised for an unsupported combination without echoing submitted values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: First stable reason code, from
            :data:`FEDERATED_COMPATIBILITY_REASON_CODES`.
        codes: Every reason code that applied, sorted.
    """

    def __init__(self, code: str, message: str, *, codes: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.codes = codes or (code,)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_error, (self.code, str(self), self.codes))


def _rebuild_error(
    code: str, message: str, codes: tuple[str, ...]
) -> FederatedCompatibilityError:
    return FederatedCompatibilityError(code, message, codes=codes)


class FederatedSchemaRole(str, Enum):
    """What a schema family records."""

    LIFECYCLE = "lifecycle"
    SCHEDULE = "schedule"
    UPDATE = "update"
    EVIDENCE = "evidence"
    PROTOCOL = "protocol"
    CAPABILITIES = "capabilities"
    MANIFEST = "manifest"

    def __str__(self) -> str:
        return self.value


class FederatedSchemaStability(str, Enum):
    """Compatibility promise of a schema family."""

    STABLE = "stable"
    EXPERIMENTAL = "experimental"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedSchemaVersion:
    """One version of a schema family as this build reads it.

    Args:
        version: Exact version label records carry, for example
            ``openmed.training.federated_round.v1``.
        fields: Top-level field names of a record at this version.
        structure_digest: ``sha256:`` digest of the validator's structure at
            this version; see :func:`compute_structure_digest`.
    """

    version: str
    fields: tuple[str, ...]
    structure_digest: str

    def __post_init__(self) -> None:
        if type(self.version) is not str or _LABEL.fullmatch(self.version) is None:
            _fail("invalid_matrix", "invalid schema version label")
        fields = _strings(self.fields, _FIELD, "invalid schema fields")
        _require_digest(self.structure_digest)
        object.__setattr__(self, "fields", fields)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the version."""

        return {
            "version": self.version,
            "fields": list(self.fields),
            "structure_digest": self.structure_digest,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedSchemaFamily:
    """A versioned record family the matrix covers.

    Args:
        name: Stable family name. Released catalog families use their
            ``private_training_schemas`` catalog name.
        module: Module that owns the family's validator.
        role: What the family records.
        stability: Compatibility promise.
        versions: Readable versions, oldest first; the last is current.
        version_field: Top-level field that carries the version label.
    """

    name: str
    module: str
    role: FederatedSchemaRole
    stability: FederatedSchemaStability
    versions: tuple[FederatedSchemaVersion, ...]
    version_field: str = "schema_version"

    def __post_init__(self) -> None:
        if type(self.name) is not str or _NAME.fullmatch(self.name) is None:
            _fail("invalid_matrix", "invalid schema family name")
        if type(self.module) is not str or _MODULE.fullmatch(self.module) is None:
            _fail("invalid_matrix", "invalid schema family module")
        if type(self.role) is not FederatedSchemaRole:
            _fail("invalid_matrix", "invalid schema family role")
        if type(self.stability) is not FederatedSchemaStability:
            _fail("invalid_matrix", "invalid schema family stability")
        if (
            type(self.version_field) is not str
            or _FIELD.fullmatch(self.version_field) is None
        ):
            _fail("invalid_matrix", "invalid schema family version field")
        versions = self.versions
        if (
            type(versions) is not tuple
            or not 1 <= len(versions) <= _MAX_ITEMS
            or any(type(item) is not FederatedSchemaVersion for item in versions)
        ):
            _fail("invalid_matrix", "invalid schema family versions")
        labels = [item.version for item in versions]
        if len(set(labels)) != len(labels):
            _fail("invalid_matrix", "duplicate schema family versions")
        if any(self.version_field not in item.fields for item in versions):
            _fail("invalid_matrix", "schema version omits its version field")

    @property
    def current(self) -> FederatedSchemaVersion:
        """Return the version new records are written at."""

        return self.versions[-1]

    @property
    def current_version(self) -> str:
        """Return the current version label."""

        return self.versions[-1].version

    def version(self, label: object) -> FederatedSchemaVersion | None:
        """Return the declared version with ``label``, or ``None``."""

        for item in self.versions:
            if item.version == label:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the family."""

        return {
            "name": self.name,
            "module": self.module,
            "role": self.role.value,
            "stability": self.stability.value,
            "version_field": self.version_field,
            "versions": [item.to_dict() for item in self.versions],
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRuntimeSupport:
    """Adapter formats and update precisions one training backend supports.

    Update precision is the quantization axis of the matrix: integer or
    sub-byte quantized updates are not supported by the v1 update schema.

    Args:
        backend: Training backend from the capability envelope.
        adapter_formats: Supported adapter update formats.
        update_dtypes: Supported update tensor dtypes.
    """

    backend: FederatedTrainingBackend
    adapter_formats: tuple[FederatedAdapterFormat, ...]
    update_dtypes: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.backend) is not FederatedTrainingBackend:
            _fail("invalid_matrix", "invalid runtime backend")
        formats = _members(self.adapter_formats, FederatedAdapterFormat)
        dtypes = self.update_dtypes
        if (
            type(dtypes) is not tuple
            or not dtypes
            or any(
                type(item) is not str or item not in _UPDATE_DTYPES for item in dtypes
            )
            or len(set(dtypes)) != len(dtypes)
        ):
            _fail("invalid_matrix", "invalid runtime update dtypes")
        object.__setattr__(self, "adapter_formats", formats)
        object.__setattr__(self, "update_dtypes", tuple(sorted(dtypes)))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the runtime support."""

        return {
            "backend": self.backend.value,
            "adapter_formats": [item.value for item in self.adapter_formats],
            "update_dtypes": list(self.update_dtypes),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedAccountantSupport:
    """A privacy accountant the matrix accepts for noised rounds.

    Args:
        schema_version: Ledger schema version the accountant writes.
        mechanisms: Noise mechanisms the accountant can account for.
    """

    schema_version: str
    mechanisms: tuple[FederatedMechanism, ...]

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or _LABEL.fullmatch(self.schema_version) is None
        ):
            _fail("invalid_matrix", "invalid accountant schema version")
        object.__setattr__(
            self, "mechanisms", _members(self.mechanisms, FederatedMechanism)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the accountant support."""

        return {
            "schema_version": self.schema_version,
            "mechanisms": [item.value for item in self.mechanisms],
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedMigrationDeclaration:
    """One declared upgrade edge between two versions of a family.

    An edge always upgrades: ``to_version`` is later in the family's version
    list than ``from_version``. A reversible edge also has a downgrade
    migrator that turns the fixture's ``after`` record back into exactly its
    ``before`` record; the downgrade runs in a separate registry so neither
    direction forms a cycle.

    Args:
        family: Family name.
        from_version: Version the upgrade reads.
        to_version: Version the upgrade writes.
        lossless: Whether the upgrade keeps every input value.
        reversible: Whether a lossless downgrade is declared too; requires
            ``lossless``.
        fixture: Fixture directory under ``tests/fixtures/migrations`` with
            ``before.json`` and ``after.json``.
    """

    family: str
    from_version: str
    to_version: str
    lossless: bool
    reversible: bool
    fixture: str

    def __post_init__(self) -> None:
        if type(self.family) is not str or _NAME.fullmatch(self.family) is None:
            _fail("invalid_matrix", "invalid migration family")
        for label in (self.from_version, self.to_version):
            if type(label) is not str or _LABEL.fullmatch(label) is None:
                _fail("invalid_matrix", "invalid migration version")
        if self.from_version == self.to_version:
            _fail("invalid_matrix", "migration must change the version")
        if type(self.lossless) is not bool or type(self.reversible) is not bool:
            _fail("invalid_matrix", "invalid migration flags")
        if self.reversible and not self.lossless:
            _fail("invalid_matrix", "a reversible migration must be lossless")
        if type(self.fixture) is not str or _FIXTURE.fullmatch(self.fixture) is None:
            _fail("invalid_matrix", "invalid migration fixture")

    @property
    def key(self) -> tuple[str, str, str]:
        """Return the upgrade key ``(family, from_version, to_version)``."""

        return (self.family, self.from_version, self.to_version)

    @property
    def inverse_key(self) -> tuple[str, str, str]:
        """Return the downgrade key ``(family, to_version, from_version)``."""

        return (self.family, self.to_version, self.from_version)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the declaration."""

        return {
            "family": self.family,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "lossless": self.lossless,
            "reversible": self.reversible,
            "fixture": self.fixture,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedMajorVersionDecision:
    """An explicit decision that authorises a breaking version change.

    Every structural change to a closed private-learning schema is breaking
    for strict readers, so every new family version and every new protocol
    version needs one.

    Args:
        subject: Family name, or :data:`PROTOCOL_DECISION_SUBJECT`.
        from_version: Version being replaced.
        to_version: New version.
        decision_ref: ``sha256:`` reference of the reviewed decision record.
    """

    subject: str
    from_version: str
    to_version: str
    decision_ref: str

    def __post_init__(self) -> None:
        if type(self.subject) is not str or _NAME.fullmatch(self.subject) is None:
            _fail("invalid_matrix", "invalid decision subject")
        for label in (self.from_version, self.to_version):
            if type(label) is not str or _LABEL.fullmatch(label) is None:
                _fail("invalid_matrix", "invalid decision version")
        if self.from_version == self.to_version:
            _fail("invalid_matrix", "a decision must change the version")
        _require_digest(self.decision_ref)

    def covers(self, subject: str, first: str, second: str) -> bool:
        """Return whether the decision covers a change in either direction."""

        return self.subject == subject and {self.from_version, self.to_version} == {
            first,
            second,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the decision."""

        return {
            "subject": self.subject,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "decision_ref": self.decision_ref,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCompatibilityMatrix:
    """An immutable, digest-identified compatibility and migration contract.

    Collections are normalized to canonical order, so the digest does not
    depend on how a caller lists them. Construction fails closed when the
    matrix contradicts itself: a family version that no declared migration
    reaches, an edge that does not upgrade, or a protocol or schema version
    change without a :class:`FederatedMajorVersionDecision`.

    Args:
        protocol_versions: Supported protocol versions such as ``v1``.
        families: Covered schema families.
        runtimes: Supported backend, adapter format and dtype combinations.
        cryptographic_primitives: Pinned cryptographic implementations.
        accountants: Privacy accountants accepted for noised rounds.
        migrations: Declared migration edges.
        decisions: Major-version decisions.
        schema_version: Exact supported matrix schema identifier.

    Raises:
        FederatedCompatibilityError: With ``invalid_matrix``,
            ``unreachable_version`` or ``missing_major_version_decision``.
    """

    protocol_versions: tuple[str, ...]
    families: tuple[FederatedSchemaFamily, ...]
    runtimes: tuple[FederatedRuntimeSupport, ...]
    cryptographic_primitives: tuple[FederatedCryptographicPrimitive, ...]
    accountants: tuple[FederatedAccountantSupport, ...] = ()
    migrations: tuple[FederatedMigrationDeclaration, ...] = ()
    decisions: tuple[FederatedMajorVersionDecision, ...] = ()
    schema_version: str = FEDERATED_COMPATIBILITY_MATRIX_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or self.schema_version != FEDERATED_COMPATIBILITY_MATRIX_SCHEMA_VERSION
        ):
            _fail("unsupported_schema", "unsupported compatibility matrix schema")
        protocols = _protocol_versions(self.protocol_versions)
        families = _typed(self.families, FederatedSchemaFamily, "families", True)
        names = [family.name for family in families]
        labels = [item.version for family in families for item in family.versions]
        if len(set(names)) != len(names) or len(set(labels)) != len(labels):
            _fail("invalid_matrix", "families or version labels are not unique")
        runtimes = _typed(self.runtimes, FederatedRuntimeSupport, "runtimes", True)
        if len({item.backend for item in runtimes}) != len(runtimes):
            _fail("invalid_matrix", "duplicate runtime backends")
        primitives = _typed(
            self.cryptographic_primitives,
            FederatedCryptographicPrimitive,
            "cryptographic primitives",
            True,
        )
        if len({item.mechanism for item in primitives}) != len(primitives) or any(
            type(item.mechanism) is not FederatedMechanism
            or any(
                type(getattr(item, name)) is not str or not getattr(item, name)
                for name in ("implementation", "requirement", "license")
            )
            for item in primitives
        ):
            _fail("invalid_matrix", "invalid cryptographic primitives")
        accountants = _typed(
            self.accountants, FederatedAccountantSupport, "accountants", False
        )
        if len({item.schema_version for item in accountants}) != len(accountants):
            _fail("invalid_matrix", "duplicate accountants")
        migrations = _typed(
            self.migrations, FederatedMigrationDeclaration, "migrations", False
        )
        decisions = _typed(
            self.decisions, FederatedMajorVersionDecision, "decisions", False
        )
        by_name = {family.name: family for family in families}
        _check_migrations(by_name, migrations, decisions)
        _check_protocol_decisions(protocols, decisions)
        object.__setattr__(self, "protocol_versions", protocols)
        object.__setattr__(
            self, "families", tuple(sorted(families, key=lambda item: item.name))
        )
        object.__setattr__(
            self,
            "runtimes",
            tuple(sorted(runtimes, key=lambda item: item.backend.value)),
        )
        object.__setattr__(
            self,
            "cryptographic_primitives",
            tuple(sorted(primitives, key=lambda item: item.mechanism.value)),
        )
        object.__setattr__(
            self,
            "accountants",
            tuple(sorted(accountants, key=lambda item: item.schema_version)),
        )
        object.__setattr__(
            self, "migrations", tuple(sorted(migrations, key=lambda item: item.key))
        )
        object.__setattr__(
            self,
            "decisions",
            tuple(
                sorted(
                    decisions,
                    key=lambda item: (item.subject, item.from_version, item.to_version),
                )
            ),
        )

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the matrix."""

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return "sha256:" + hashlib.sha256(_DOMAIN + canonical).hexdigest()

    def family(self, name: object) -> FederatedSchemaFamily | None:
        """Return the family called ``name``, or ``None``."""

        for family in self.families:
            if family.name == name:
                return family
        return None

    def family_for_version(self, label: object) -> FederatedSchemaFamily | None:
        """Return the family that declares version ``label``, or ``None``."""

        for family in self.families:
            if family.version(label) is not None:
                return family
        return None

    def migration(
        self, family: str, from_version: str, to_version: str
    ) -> FederatedMigrationDeclaration | None:
        """Return the declared edge, or ``None``."""

        for item in self.migrations:
            if item.key == (family, from_version, to_version):
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical order."""

        return {
            "schema_version": self.schema_version,
            "protocol_versions": list(self.protocol_versions),
            "families": [item.to_dict() for item in self.families],
            "runtimes": [item.to_dict() for item in self.runtimes],
            "cryptographic_primitives": [
                _primitive_dict(item) for item in self.cryptographic_primitives
            ],
            "accountants": [item.to_dict() for item in self.accountants],
            "migrations": [item.to_dict() for item in self.migrations],
            "decisions": [item.to_dict() for item in self.decisions],
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedCompatibilityMatrix:
        """Validate a JSON-style mapping with exactly the matrix fields.

        Args:
            payload: Built-in dictionary, for example a peer's published matrix.

        Returns:
            The validated matrix in canonical order.

        Raises:
            FederatedCompatibilityError: With ``invalid_fields`` for missing or
                extra fields at any level, or a construction code.
        """

        payload = _fields(payload, _MATRIX_FIELDS)
        return cls(
            schema_version=payload["schema_version"],
            protocol_versions=tuple(_list(payload["protocol_versions"])),
            families=tuple(_parse_family(item) for item in _list(payload["families"])),
            runtimes=tuple(_parse_runtime(item) for item in _list(payload["runtimes"])),
            cryptographic_primitives=tuple(
                _parse_primitive(item)
                for item in _list(payload["cryptographic_primitives"])
            ),
            accountants=tuple(
                _parse_accountant(item) for item in _list(payload["accountants"])
            ),
            migrations=tuple(
                FederatedMigrationDeclaration(**_fields(item, _MIGRATION_FIELDS))
                for item in _list(payload["migrations"])
            ),
            decisions=tuple(
                FederatedMajorVersionDecision(**_fields(item, _DECISION_FIELDS))
                for item in _list(payload["decisions"])
            ),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedCompatibilityMatrix:
        """Parse bounded JSON, rejecting duplicate keys and every number.

        Raises:
            FederatedCompatibilityError: On invalid JSON or an invalid matrix.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid compatibility matrix JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_int=_reject_number,
                parse_float=_reject_number,
                parse_constant=_reject_number,
            )
        except FederatedCompatibilityError as error:
            raise FederatedCompatibilityError(error.code, str(error)) from None
        except (ValueError, RecursionError):
            raise FederatedCompatibilityError(
                "invalid_json", "invalid compatibility matrix JSON"
            ) from None
        return cls.from_dict(decoded)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCompatibilityReport:
    """Value-free outcome of one compatibility check.

    Attributes:
        check: ``artifact_import`` or ``enrollment``.
        accepted: Whether the combination may proceed unchanged.
        reason_codes: Sorted reason codes; empty when accepted.
        matrix_digest: Digest of the matrix the check used.
        family: Family name, when the record's family is known.
        version: Version label, when it is declared by the matrix.
        record_digest: Canonical digest of an imported record.
    """

    check: str
    accepted: bool
    reason_codes: tuple[str, ...]
    matrix_digest: str
    family: str | None = None
    version: str | None = None
    record_digest: str | None = None

    def require(self) -> None:
        """Raise unless the check accepted the combination.

        Raises:
            FederatedCompatibilityError: With the first reason code as
                ``code`` and every reason code as ``codes``.
        """

        if not self.accepted:
            raise FederatedCompatibilityError(
                self.reason_codes[0],
                f"{self.check} compatibility check failed",
                codes=self.reason_codes,
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the report."""

        return {
            "check": self.check,
            "accepted": self.accepted,
            "reason_codes": list(self.reason_codes),
            "matrix_digest": self.matrix_digest,
            "family": self.family,
            "version": self.version,
            "record_digest": self.record_digest,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedMatrixAgreement:
    """What two compatibility matrices have in common.

    Attributes:
        accepted: Whether the peers can exchange records at all.
        reason_codes: Sorted reason codes; empty when accepted.
        local_digest: Digest of the local matrix.
        remote_digest: Digest of the remote matrix.
        protocol_versions: Protocol versions both support.
        family_versions: ``(family, versions)`` pairs both read identically.
        accountants: Accountant schema versions both accept.
    """

    accepted: bool
    reason_codes: tuple[str, ...]
    local_digest: str
    remote_digest: str
    protocol_versions: tuple[str, ...]
    family_versions: tuple[tuple[str, tuple[str, ...]], ...]
    accountants: tuple[str, ...]

    def require(self) -> None:
        """Raise unless the matrices agree.

        Raises:
            FederatedCompatibilityError: With the first reason code as
                ``code`` and every reason code as ``codes``.
        """

        if not self.accepted:
            raise FederatedCompatibilityError(
                self.reason_codes[0],
                "compatibility matrices do not agree",
                codes=self.reason_codes,
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the agreement."""

        return {
            "accepted": self.accepted,
            "reason_codes": list(self.reason_codes),
            "local_digest": self.local_digest,
            "remote_digest": self.remote_digest,
            "protocol_versions": list(self.protocol_versions),
            "family_versions": [
                {"family": family, "versions": list(versions)}
                for family, versions in self.family_versions
            ],
            "accountants": list(self.accountants),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def _catalog_structure(name: str) -> Callable[[], dict[str, Any]]:
    def build() -> dict[str, Any]:
        from openmed.training.private_training_schemas import build_schema

        return build_schema(name)

    return build


def _protocol_profile_structure() -> dict[str, Any]:
    from openmed.training.federated import protocol
    from openmed.training.federated_schedule import FEDERATED_SCHEDULE_PHASES

    return {
        "schema_version": protocol.FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION,
        "fields": sorted(protocol._FIELDS),
        "protocol_versions": sorted(protocol.SUPPORTED_FEDERATED_PROTOCOL_VERSIONS),
        "mechanisms": _values(protocol.FederatedMechanism),
        "required_mechanisms": sorted(
            item.value for item in protocol.REQUIRED_FEDERATED_MECHANISMS
        ),
        "round_phases": [item.value for item in FEDERATED_SCHEDULE_PHASES],
        "trust_assumptions": _values(protocol.FederatedTrustAssumption),
        "threats": _values(protocol.FederatedThreat),
    }


def _client_capabilities_structure() -> dict[str, Any]:
    from openmed.training.federated import capabilities

    return {
        "schema_version": capabilities.FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION,
        "fields": sorted(capabilities._FIELDS),
        "privacy_limit_fields": sorted(capabilities._LIMIT_FIELDS),
        "mechanisms": _values(FederatedMechanism),
        "training_backends": _values(capabilities.FederatedTrainingBackend),
        "adapter_formats": _values(capabilities.FederatedAdapterFormat),
        "resource_classes": _values(capabilities.FederatedResourceClass),
        "example_count_bands": _values(capabilities.FederatedExampleCountBand),
    }


def _round_manifest_structure() -> dict[str, Any]:
    from openmed.training.federated import capabilities, round_manifest
    from openmed.training.federated_schedule import FEDERATED_SCHEDULE_SCHEMA_VERSION
    from openmed.training.federated_update_metadata import _DTYPES

    return {
        "schema_version": round_manifest.FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION,
        "fields": sorted(round_manifest._MANIFEST_FIELDS),
        "update_policy_fields": sorted(round_manifest._POLICY_FIELDS),
        "parameter_fields": sorted(round_manifest._PARAMETER_FIELDS),
        "parameter_dtypes": sorted(_DTYPES),
        "optimizer_fields": sorted(round_manifest._OPTIMIZER_FIELDS),
        "optimizers": _values(round_manifest.FederatedOptimizer),
        "privacy_fields": sorted(round_manifest._PRIVACY_FIELDS),
        "cohort_fields": sorted(round_manifest._COHORT_FIELDS),
        "example_count_bands": _values(capabilities.FederatedExampleCountBand),
        "schedule_schema_version": FEDERATED_SCHEDULE_SCHEMA_VERSION,
    }


_STRUCTURES: Final[Mapping[str, Callable[[], dict[str, Any]]]] = MappingProxyType(
    {
        "federated_aggregate_metric": _catalog_structure("federated_aggregate_metric"),
        "federated_client_capabilities": _client_capabilities_structure,
        "federated_protocol_profile": _protocol_profile_structure,
        "federated_round_lifecycle": _catalog_structure("federated_round_lifecycle"),
        "federated_round_manifest": _round_manifest_structure,
        "federated_round_schedule": _catalog_structure("federated_round_schedule"),
        "federated_round_status": _catalog_structure("federated_round_status"),
        "federated_update_metadata": _catalog_structure("federated_update_metadata"),
    }
)


def federated_schema_structure(family: str) -> dict[str, Any]:
    """Return the live structural description of a built-in family.

    Released catalog families are described by their JSON Schema from
    :mod:`openmed.training.private_training_schemas`. Experimental families
    are described by their closed field sets and enum values.

    Args:
        family: Built-in family name.

    Returns:
        A fresh JSON-compatible mapping.

    Raises:
        FederatedCompatibilityError: With ``unknown_family``.
    """

    if type(family) is not str or family not in _STRUCTURES:
        _fail("unknown_family", "unknown schema family")
    return _STRUCTURES[family]()


def federated_schema_fields(family: str) -> tuple[str, ...]:
    """Return the live top-level field names of a built-in family.

    Raises:
        FederatedCompatibilityError: With ``unknown_family``.
    """

    structure = federated_schema_structure(family)
    fields = structure.get("required", structure.get("fields"))
    return tuple(sorted(fields))


def compute_structure_digest(family: str) -> str:
    """Return the ``sha256:`` structure digest of a built-in family.

    Raises:
        FederatedCompatibilityError: With ``unknown_family``.
    """

    canonical = json.dumps(
        federated_schema_structure(family),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(_STRUCTURE_DOMAIN + canonical).hexdigest()


def detect_schema_drift(
    matrix: FederatedCompatibilityMatrix | None = None,
) -> tuple[str, ...]:
    """Return built-in families whose live structure differs from the matrix.

    A family drifts when its current version's pinned field set or structure
    digest no longer matches the live validator. The fix is a new version, a
    declared migration and a :class:`FederatedMajorVersionDecision`, never a
    silent re-pin. Families this build has no description for are skipped.

    Args:
        matrix: Matrix to check; :data:`DEFAULT_FEDERATED_COMPATIBILITY_MATRIX`
            when omitted.

    Returns:
        Sorted drifting family names; empty when every pin matches.
    """

    matrix = _matrix(matrix)
    drifted = []
    for family in matrix.families:
        if family.name not in _STRUCTURES:
            continue
        current = family.current
        if current.fields != federated_schema_fields(family.name) or not (
            hmac.compare_digest(
                current.structure_digest, compute_structure_digest(family.name)
            )
        ):
            drifted.append(family.name)
    return tuple(drifted)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def check_artifact_import(
    record: object,
    *,
    family: str | None = None,
    matrix: FederatedCompatibilityMatrix | None = None,
) -> FederatedCompatibilityReport:
    """Check that a metadata record may be imported before parsing it.

    The record's family is taken from ``family`` or identified from its
    version label. Its version must be declared, its top-level field set must
    match that version exactly, and it must be at the current version; an
    older declared version reports ``migration_required``. Content rules stay
    with the family's own validator, which runs after this check.

    Args:
        record: JSON-style record received from another installation.
        family: Expected family name, when the caller knows it.
        matrix: Matrix to check against; the default matrix when omitted.

    Returns:
        A value-free report. Unknown labels and fields are never echoed.
    """

    matrix = _matrix(matrix)

    def report(
        codes: tuple[str, ...],
        name: str | None = None,
        version: str | None = None,
        digest: str | None = None,
    ) -> FederatedCompatibilityReport:
        return FederatedCompatibilityReport(
            check="artifact_import",
            accepted=not codes,
            reason_codes=codes,
            matrix_digest=matrix.digest,
            family=name,
            version=version,
            record_digest=digest,
        )

    if type(record) is not dict or any(type(key) is not str for key in record):
        return report(("invalid_record",))
    try:
        digest = record_digest(record)
    except (TypeError, ValueError):
        return report(("invalid_record",))
    if family is None:
        found = next(
            (
                item
                for item in matrix.families
                if item.version(record.get(item.version_field)) is not None
            ),
            None,
        )
    else:
        found = matrix.family(family)
    if found is None:
        return report(("unknown_family",), digest=digest)
    declared = found.version(record.get(found.version_field))
    if declared is None:
        return report(("unknown_version",), found.name, digest=digest)
    if tuple(sorted(record)) != declared.fields:
        return report(("field_set_mismatch",), found.name, declared.version, digest)
    if declared.version != found.current_version:
        return report(("migration_required",), found.name, declared.version, digest)
    return report((), found.name, declared.version, digest)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def check_enrollment_compatibility(
    capabilities: FederatedClientCapabilities,
    *,
    profile: FederatedProtocolProfile,
    manifest: FederatedRoundManifest,
    accountant_schema_version: str | None = None,
    matrix: FederatedCompatibilityMatrix | None = None,
) -> FederatedCompatibilityReport:
    """Check a client, profile and round against the matrix before enrollment.

    The check covers record and protocol versions, the profile binding,
    privacy limits and mechanisms, cryptographic primitives, the
    backend/adapter/dtype combination and the privacy accountant. It does not
    compare a client's resources or example-count band with round
    requirements; that is the capability-compatibility preflight's job.

    Args:
        capabilities: The client's validated capability envelope.
        profile: The verified protocol profile the round runs under.
        manifest: The verified round manifest.
        accountant_schema_version: Ledger schema version of the accountant the
            round will use; required when the round adds DP noise.
        matrix: Matrix to check against; the default matrix when omitted.

    Returns:
        A value-free report with every applicable reason code.

    Raises:
        TypeError: If an argument has the wrong type.
    """

    if type(capabilities) is not FederatedClientCapabilities:
        raise TypeError("capabilities must be FederatedClientCapabilities")
    if type(profile) is not FederatedProtocolProfile:
        raise TypeError("profile must be FederatedProtocolProfile")
    if type(manifest) is not FederatedRoundManifest:
        raise TypeError("manifest must be FederatedRoundManifest")
    if accountant_schema_version is not None and (
        type(accountant_schema_version) is not str
    ):
        raise TypeError("accountant_schema_version must be a string or None")
    matrix = _matrix(matrix)
    codes: set[str] = set()

    for name, label in (
        ("federated_client_capabilities", capabilities.schema_version),
        ("federated_protocol_profile", profile.schema_version),
        ("federated_round_manifest", manifest.schema_version),
        ("federated_round_schedule", manifest.schedule.schema_version),
        ("federated_update_metadata", FEDERATED_UPDATE_METADATA_SCHEMA_VERSION),
    ):
        family = matrix.family(name)
        if family is None or family.current_version != label:
            codes.add("unsupported_schema_version")

    if (
        profile.protocol_version not in matrix.protocol_versions
        or profile.protocol_version not in capabilities.protocol_versions
    ):
        codes.add("unsupported_protocol_version")
    if not hmac.compare_digest(profile.digest, manifest.protocol_profile_digest):
        codes.add("profile_mismatch")
    used = manifest.privacy.mechanisms
    if not all(profile.allows(item) for item in used):
        codes.add("profile_disallows_mechanism")
    limits = capabilities.privacy_limits
    required = set()
    if limits.requires_clipping:
        required.add(FederatedMechanism.L2_UPDATE_CLIPPING)
    if limits.requires_dp_noise:
        required.add(FederatedMechanism.GAUSSIAN_DP_NOISE)
    if not all(profile.allows(item) for item in required):
        codes.add("privacy_limits_not_allowed")
    if not _limits_met(capabilities, manifest):
        codes.add("privacy_limits_not_met")

    pinned = {item.mechanism: item for item in matrix.cryptographic_primitives}
    for mechanism, primitive in FEDERATED_CRYPTOGRAPHIC_PRIMITIVES.items():
        if profile.allows(mechanism) and pinned.get(mechanism) != primitive:
            codes.add("cryptographic_profile_mismatch")

    policy = manifest.update_policy
    adapter = _adapter_format(policy.adapter_format)
    if adapter is None or adapter not in capabilities.adapter_formats:
        codes.add("unsupported_adapter_format")
    dtypes = {parameter.dtype for parameter in policy.parameters}
    if not any(
        runtime.backend in capabilities.training_backends
        and adapter in runtime.adapter_formats
        and dtypes <= set(runtime.update_dtypes)
        for runtime in matrix.runtimes
    ):
        codes.add("unsupported_runtime_combination")

    if FederatedMechanism.GAUSSIAN_DP_NOISE in used:
        if accountant_schema_version is None:
            codes.add("privacy_accountant_required")
        elif not any(
            item.schema_version == accountant_schema_version
            and FederatedMechanism.GAUSSIAN_DP_NOISE in item.mechanisms
            for item in matrix.accountants
        ):
            codes.add("unsupported_privacy_accountant")

    ordered = tuple(sorted(codes))
    return FederatedCompatibilityReport(
        check="enrollment",
        accepted=not ordered,
        reason_codes=ordered,
        matrix_digest=matrix.digest,
    )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def negotiate_compatibility(
    local: FederatedCompatibilityMatrix, remote: FederatedCompatibilityMatrix
) -> FederatedMatrixAgreement:
    """Compare a local matrix with a peer's before any record is exchanged.

    Peers agree when they share a protocol version, every local family has a
    version both read identically (same fields and structure digest), the
    cryptographic primitives are identical, and, when both accept privacy
    accountants, at least one is shared. A version label that both declare
    with different structure is reported as ``family_structure_mismatch``:
    the same name would mean two different things.

    Args:
        local: This installation's matrix.
        remote: The peer's matrix, for example parsed with
            :meth:`FederatedCompatibilityMatrix.from_json`.

    Returns:
        A value-free agreement.

    Raises:
        TypeError: If either argument is not a matrix.
    """

    if type(local) is not FederatedCompatibilityMatrix:
        raise TypeError("local must be FederatedCompatibilityMatrix")
    if type(remote) is not FederatedCompatibilityMatrix:
        raise TypeError("remote must be FederatedCompatibilityMatrix")
    codes: set[str] = set()
    protocols = tuple(
        item for item in local.protocol_versions if item in remote.protocol_versions
    )
    if not protocols:
        codes.add("no_common_protocol_version")
    shared: list[tuple[str, tuple[str, ...]]] = []
    for family in local.families:
        peer = remote.family(family.name)
        common: list[str] = []
        if peer is not None:
            for item in family.versions:
                other = peer.version(item.version)
                if other is None:
                    continue
                if other.fields != item.fields or not hmac.compare_digest(
                    other.structure_digest, item.structure_digest
                ):
                    codes.add("family_structure_mismatch")
                else:
                    common.append(item.version)
        if not common:
            codes.add("no_common_family_version")
        else:
            shared.append((family.name, tuple(common)))
    if local.cryptographic_primitives != remote.cryptographic_primitives:
        codes.add("cryptographic_profile_mismatch")
    accountants = tuple(
        item.schema_version for item in local.accountants if item in remote.accountants
    )
    if local.accountants and remote.accountants and not accountants:
        codes.add("unsupported_privacy_accountant")
    ordered = tuple(sorted(codes))
    return FederatedMatrixAgreement(
        accepted=not ordered,
        reason_codes=ordered,
        local_digest=local.digest,
        remote_digest=remote.digest,
        protocol_versions=protocols,
        family_versions=tuple(shared),
        accountants=accountants,
    )


FEDERATED_MIGRATORS: Final[Mapping[tuple[str, str, str], Migrator]] = MappingProxyType(
    {}
)
"""Built-in migrators by ``(family, from_version, to_version)``.

Upgrade migrators use a declaration's :attr:`~FederatedMigrationDeclaration.key`
and downgrade migrators its
:attr:`~FederatedMigrationDeclaration.inverse_key`. Empty in OpenMed 4.2:
every private-learning family is at its first version.
"""


class FederatedMigrationDirection(str, Enum):
    """Which way a migration registry moves records."""

    UPGRADE = "upgrade"
    DOWNGRADE = "downgrade"

    def __str__(self) -> str:
        return self.value


def register_federated_migrations(
    registry: MigratorRegistry,
    *,
    matrix: FederatedCompatibilityMatrix | None = None,
    migrators: Mapping[tuple[str, str, str], Migrator] | None = None,
    direction: FederatedMigrationDirection = FederatedMigrationDirection.UPGRADE,
) -> tuple[MigrationEdge, ...]:
    """Register the matrix's families and declared edges in a record registry.

    Every family becomes a record schema recognised by its version label. An
    upgrade registry targets each family's current version and holds every
    declared edge; a downgrade registry targets the oldest version and holds
    the inverse of every reversible edge, so neither registry has a cycle. In
    an upgrade registry a family already registered at the same current
    version is reused, so this composes with the private-training schema
    catalog's own registration. Every declared edge needs exactly one
    migrator for the direction, and every migrator one declaration.

    Args:
        registry: Stored-record migration registry to populate.
        matrix: Matrix whose declarations to register; the default matrix
            when omitted.
        migrators: Migrators by edge key; :data:`FEDERATED_MIGRATORS` when
            omitted.
        direction: Upgrade or downgrade.

    Returns:
        The registered edges in declaration order.

    Raises:
        FederatedCompatibilityError: With ``missing_migrator``,
            ``migration_not_declared`` or ``invalid_matrix`` when a family is
            already registered at another version.
        MigratorRegistrationError: If the registry rejects an edge.
    """

    if type(registry) is not MigratorRegistry:
        raise TypeError("registry must be MigratorRegistry")
    if type(direction) is not FederatedMigrationDirection:
        raise TypeError("direction must be FederatedMigrationDirection")
    matrix = _matrix(matrix)
    table = FEDERATED_MIGRATORS if migrators is None else migrators
    upgrade = direction is FederatedMigrationDirection.UPGRADE
    declared = {item.key for item in matrix.migrations} | {
        item.inverse_key for item in matrix.migrations if item.reversible
    }
    if any(key not in declared for key in table):
        _fail("migration_not_declared", "a migrator has no declared migration")
    edges = [
        (item.key if upgrade else item.inverse_key, item)
        for item in matrix.migrations
        if upgrade or item.reversible
    ]
    if any(key not in table or not callable(table[key]) for key, _ in edges):
        _fail("missing_migrator", "a declared migration has no migrator")
    existing = {schema.schema_id: schema for schema in registry.schemas()}
    for family in matrix.families:
        target = family.current_version if upgrade else family.versions[0].version
        schema = existing.get(family.name)
        if schema is None:
            registry.register_schema(
                family.name,
                current_version=target,
                version_field=family.version_field,
                matcher=_VersionLabels(
                    family.version_field,
                    tuple(item.version for item in family.versions),
                ),
            )
        elif schema.current_version != target or (
            schema.version_field != family.version_field
        ):
            _fail("invalid_matrix", "family is registered at another version")
    return tuple(
        registry.register_migrator(
            key[0],
            key[1],
            key[2],
            table[key],
            lossless=item.lossless,
            fixture=item.fixture,
        )
        for key, item in edges
    )


def federated_migration_registry(
    *,
    matrix: FederatedCompatibilityMatrix | None = None,
    migrators: Mapping[tuple[str, str, str], Migrator] | None = None,
    direction: FederatedMigrationDirection = FederatedMigrationDirection.UPGRADE,
) -> MigratorRegistry:
    """Return a fresh record registry holding only the matrix's migrations.

    Raises:
        FederatedCompatibilityError: As :func:`register_federated_migrations`.
    """

    registry = MigratorRegistry()
    register_federated_migrations(
        registry, matrix=matrix, migrators=migrators, direction=direction
    )
    return registry


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def migrate_federated_record(
    record: object,
    *,
    family: str,
    to_version: str | None = None,
    matrix: FederatedCompatibilityMatrix | None = None,
    migrators: Mapping[tuple[str, str, str], Migrator] | None = None,
) -> RecordMigrationResult:
    """Migrate one metadata record along declared edges only.

    The source must be a declared version of ``family`` with that version's
    exact field set, and the target must be declared too. A target later
    than the source upgrades; an earlier target downgrades and is refused
    unless every step on the way is reversible. The migrated record must
    have the target's exact field set. The migration runs in memory on a copy
    through :mod:`openmed.core.record_migrations` and returns its value-free
    report.

    Args:
        record: JSON-style record at any declared version.
        family: Family name.
        to_version: Target version; the family's current version when omitted.
        matrix: Matrix to use; the default matrix when omitted.
        migrators: Migrators by edge key; :data:`FEDERATED_MIGRATORS` when
            omitted.

    Returns:
        The migrated record and its report. A record already at the target
        has an empty step list.

    Raises:
        FederatedCompatibilityError: With an import code, ``unknown_version``,
            ``migration_not_declared``, ``missing_migrator`` or
            ``migration_refused``.
    """

    matrix = _matrix(matrix)
    source = check_artifact_import(record, family=family, matrix=matrix)
    if source.reason_codes not in ((), ("migration_required",)):
        source.require()
    found = matrix.family(family)
    assert found is not None and source.version is not None
    target = found.current if to_version is None else found.version(to_version)
    if target is None:
        _fail("unknown_version", "unknown target version")
    labels = [item.version for item in found.versions]
    direction = (
        FederatedMigrationDirection.DOWNGRADE
        if labels.index(target.version) < labels.index(source.version)
        else FederatedMigrationDirection.UPGRADE
    )
    registry = federated_migration_registry(
        matrix=matrix, migrators=migrators, direction=direction
    )
    try:
        result = registry.migrate_record(
            record,  # type: ignore[arg-type]
            schema_id=found.name,
            to_version=target.version,
        )
    except RecordMigrationRefused as error:
        if error.refusal.reason == "no_path":
            _fail("migration_not_declared", "no declared migration path")
        _fail("migration_refused", "record migration was refused")
    migrated = result.record
    if (
        migrated.get(found.version_field) != target.version
        or tuple(sorted(migrated)) != target.fields
    ):
        _fail("migration_refused", "migrated record does not match its version")
    return result


@dataclass(frozen=True, slots=True)
class _VersionLabels:
    """Recognise records by an exact declared version label."""

    version_field: str
    labels: tuple[str, ...]

    def __call__(self, record: Mapping[str, Any]) -> bool:
        return record.get(self.version_field) in self.labels


def _check_migrations(
    families: Mapping[str, FederatedSchemaFamily],
    migrations: tuple[FederatedMigrationDeclaration, ...],
    decisions: tuple[FederatedMajorVersionDecision, ...],
) -> None:
    pairs = {
        (item.family, *sorted((item.from_version, item.to_version)))
        for item in migrations
    }
    if len(pairs) != len(migrations):
        _fail("invalid_matrix", "duplicate migration declarations")
    graph: dict[str, dict[str, set[str]]] = {name: {} for name in families}
    for item in migrations:
        family = families.get(item.family)
        if family is None:
            _fail("invalid_matrix", "migration names an undeclared family")
        labels = [version.version for version in family.versions]
        if (
            item.from_version not in labels
            or item.to_version not in labels
            or labels.index(item.to_version) < labels.index(item.from_version)
        ):
            _fail("invalid_matrix", "migration does not upgrade declared versions")
        if not any(
            decision.covers(item.family, item.from_version, item.to_version)
            for decision in decisions
        ):
            _fail(
                "missing_major_version_decision",
                "a schema version change has no major-version decision",
            )
        graph[item.family].setdefault(item.from_version, set()).add(item.to_version)
    for name, family in families.items():
        reachable = _reachable_to(graph[name], family.current_version)
        if any(item.version not in reachable for item in family.versions):
            _fail("unreachable_version", "a declared version cannot reach current")
    subjects = set(families) | {PROTOCOL_DECISION_SUBJECT}
    if any(decision.subject not in subjects for decision in decisions):
        _fail("invalid_matrix", "a decision names an unknown subject")


def _reachable_to(graph: Mapping[str, set[str]], target: str) -> set[str]:
    reverse: dict[str, set[str]] = {}
    for source, targets in graph.items():
        for item in targets:
            reverse.setdefault(item, set()).add(source)
    seen = {target}
    pending = deque([target])
    while pending:
        for source in reverse.get(pending.popleft(), ()):
            if source not in seen:
                seen.add(source)
                pending.append(source)
    return seen


def _check_protocol_decisions(
    versions: tuple[str, ...], decisions: tuple[FederatedMajorVersionDecision, ...]
) -> None:
    for previous, current in zip(versions, versions[1:]):
        if not any(
            decision.covers(PROTOCOL_DECISION_SUBJECT, previous, current)
            for decision in decisions
        ):
            _fail(
                "missing_major_version_decision",
                "a protocol version change has no major-version decision",
            )


def _protocol_versions(value: object) -> tuple[str, ...]:
    if (
        type(value) is not tuple
        or not 1 <= len(value) <= _MAX_ITEMS
        or any(
            type(item) is not str or _PROTOCOL_VERSION.fullmatch(item) is None
            for item in value
        )
        or len(set(value)) != len(value)
    ):
        _fail("invalid_matrix", "invalid protocol versions")
    return tuple(sorted(value, key=lambda item: int(item[1:])))


def _limits_met(
    capabilities: FederatedClientCapabilities, manifest: FederatedRoundManifest
) -> bool:
    limits = capabilities.privacy_limits
    privacy = manifest.privacy
    if privacy.minimum_group_size < limits.minimum_group_size:
        return False
    if limits.requires_clipping and privacy.clipping_norm is None:
        return False
    if limits.requires_dp_noise:
        if privacy.noise_multiplier is None:
            return False
        assert limits.max_epsilon is not None and limits.max_delta is not None
        assert privacy.target_epsilon is not None
        assert privacy.target_delta is not None
        if (
            privacy.target_epsilon > limits.max_epsilon
            or privacy.target_delta > limits.max_delta
        ):
            return False
    return True


def _adapter_format(value: str) -> FederatedAdapterFormat | None:
    for member in FederatedAdapterFormat:
        if member.value == value:
            return member
    return None


def _matrix(
    value: FederatedCompatibilityMatrix | None,
) -> FederatedCompatibilityMatrix:
    if value is None:
        return DEFAULT_FEDERATED_COMPATIBILITY_MATRIX
    if type(value) is not FederatedCompatibilityMatrix:
        raise TypeError("matrix must be FederatedCompatibilityMatrix")
    return value


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedCompatibilityError(code, message)


def _require_digest(value: object) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail("invalid_matrix", "invalid sha256 digest reference")


def _strings(value: object, pattern: re.Pattern[str], message: str) -> tuple[str, ...]:
    if (
        type(value) is not tuple
        or not 1 <= len(value) <= _MAX_ITEMS
        or any(
            type(item) is not str or pattern.fullmatch(item) is None for item in value
        )
        or len(set(value)) != len(value)
    ):
        _fail("invalid_matrix", message)
    return tuple(sorted(value))


_Member = TypeVar("_Member", bound=Enum)
_Item = TypeVar("_Item")


def _members(value: object, kind: type[_Member]) -> tuple[_Member, ...]:
    if (
        type(value) is not tuple
        or not value
        or any(type(item) is not kind for item in value)
        or len(set(value)) != len(value)
    ):
        _fail("invalid_matrix", "invalid enumerated values")
    return tuple(sorted(value, key=lambda item: item.value))


def _typed(
    value: object, kind: type[_Item], field: str, required: bool
) -> tuple[_Item, ...]:
    if (
        type(value) is not tuple
        or len(value) > _MAX_ITEMS
        or (required and not value)
        or any(type(item) is not kind for item in value)
    ):
        _fail("invalid_matrix", f"invalid matrix {field}")
    return value


def _values(kind: type[Enum]) -> list[str]:
    return sorted(member.value for member in kind)


def _primitive_dict(item: FederatedCryptographicPrimitive) -> dict[str, str]:
    return {
        "mechanism": item.mechanism.value,
        "implementation": item.implementation,
        "requirement": item.requirement,
        "license": item.license,
    }


def _fields(payload: object, expected: frozenset[str]) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail("invalid_fields", "invalid compatibility matrix fields")
    return dict(payload)


def _list(value: object) -> list[Any]:
    if type(value) is not list or len(value) > _MAX_ITEMS:
        _fail("invalid_fields", "invalid compatibility matrix list")
    return value


def _enum(value: object, kind: type[_Member]) -> _Member:
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail("invalid_matrix", "unknown enumerated value")
    return known[value]


def _parse_family(payload: object) -> FederatedSchemaFamily:
    payload = _fields(payload, _FAMILY_FIELDS)
    versions = []
    for item in _list(payload["versions"]):
        item = _fields(item, _VERSION_FIELDS)
        versions.append(
            FederatedSchemaVersion(
                version=item["version"],
                fields=tuple(_list(item["fields"])),
                structure_digest=item["structure_digest"],
            )
        )
    return FederatedSchemaFamily(
        name=payload["name"],
        module=payload["module"],
        role=_enum(payload["role"], FederatedSchemaRole),
        stability=_enum(payload["stability"], FederatedSchemaStability),
        version_field=payload["version_field"],
        versions=tuple(versions),
    )


def _parse_runtime(payload: object) -> FederatedRuntimeSupport:
    payload = _fields(payload, _RUNTIME_FIELDS)
    return FederatedRuntimeSupport(
        backend=_enum(payload["backend"], FederatedTrainingBackend),
        adapter_formats=tuple(
            _enum(item, FederatedAdapterFormat)
            for item in _list(payload["adapter_formats"])
        ),
        update_dtypes=tuple(_list(payload["update_dtypes"])),
    )


def _parse_primitive(payload: object) -> FederatedCryptographicPrimitive:
    payload = _fields(payload, _PRIMITIVE_FIELDS)
    return FederatedCryptographicPrimitive(
        mechanism=_enum(payload["mechanism"], FederatedMechanism),
        implementation=payload["implementation"],
        requirement=payload["requirement"],
        license=payload["license"],
    )


def _parse_accountant(payload: object) -> FederatedAccountantSupport:
    payload = _fields(payload, _ACCOUNTANT_FIELDS)
    return FederatedAccountantSupport(
        schema_version=payload["schema_version"],
        mechanisms=tuple(
            _enum(item, FederatedMechanism) for item in _list(payload["mechanisms"])
        ),
    )


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate compatibility matrix fields")
        result[key] = value
    return result


def _reject_number(value: str) -> None:
    _fail("invalid_json", "unexpected compatibility matrix number")


def _family(
    name: str,
    module: str,
    role: FederatedSchemaRole,
    stability: FederatedSchemaStability,
    version: str,
    fields: tuple[str, ...],
    structure_digest: str,
) -> FederatedSchemaFamily:
    return FederatedSchemaFamily(
        name=name,
        module=module,
        role=role,
        stability=stability,
        versions=(
            FederatedSchemaVersion(
                version=version, fields=fields, structure_digest=structure_digest
            ),
        ),
    )


_STABLE = FederatedSchemaStability.STABLE
_EXPERIMENTAL = FederatedSchemaStability.EXPERIMENTAL

# Field sets and structure digests are pinned literals, not derived from the
# live validators, so a structural change without a new version is detected
# by detect_schema_drift() instead of being absorbed silently.
DEFAULT_FEDERATED_COMPATIBILITY_MATRIX: Final = FederatedCompatibilityMatrix(
    protocol_versions=(FEDERATED_PROTOCOL_VERSION,),
    families=(
        _family(
            "federated_aggregate_metric",
            "openmed.training.federated_metrics",
            FederatedSchemaRole.EVIDENCE,
            _STABLE,
            "openmed.training.federated_metric.v1",
            (
                "aggregate_value",
                "clipping_lower_bound",
                "clipping_upper_bound",
                "confidence_level",
                "metric_id",
                "metric_kind",
                "minimum_group_size",
                "participant_count_band",
                "privacy_mechanism",
                "privacy_mechanism_version",
                "schema_version",
                "uncertainty_lower_bound",
                "uncertainty_method",
                "uncertainty_upper_bound",
            ),
            "sha256:dbb994fec1842506f4993d6e28a2afd326ff36674845cdda82926f79b615469c",
        ),
        _family(
            "federated_client_capabilities",
            "openmed.training.federated.capabilities",
            FederatedSchemaRole.CAPABILITIES,
            _EXPERIMENTAL,
            "openmed.training.federated.client_capabilities.v1",
            (
                "adapter_formats",
                "deterministic_kernels",
                "example_count_band",
                "mechanisms",
                "privacy_limits",
                "protocol_versions",
                "resource_class",
                "schema_version",
                "training_backends",
            ),
            "sha256:50fa8fee21721d63f0f944282b6a492cbede600972a6cc3d84667bdd0997159e",
        ),
        _family(
            "federated_protocol_profile",
            "openmed.training.federated.protocol",
            FederatedSchemaRole.PROTOCOL,
            _EXPERIMENTAL,
            "openmed.training.federated.protocol_profile.v1",
            (
                "mechanisms",
                "protocol_version",
                "round_phases",
                "schema_version",
                "threats",
                "trust_assumptions",
            ),
            "sha256:d21468f99805256e3b55ff9e4c3e6965795c20745d7227ec72b9b4b4eada243c",
        ),
        _family(
            "federated_round_lifecycle",
            "openmed.training.federated_round",
            FederatedSchemaRole.LIFECYCLE,
            _STABLE,
            "openmed.training.federated_round.v1",
            (
                "schema_version",
                "state",
            ),
            "sha256:4319ed1cabdc3c8b54fd2ab5a0e0a7b8dfd9a095d0604a679dafb2a02e8ff8b1",
        ),
        _family(
            "federated_round_manifest",
            "openmed.training.federated.round_manifest",
            FederatedSchemaRole.MANIFEST,
            _EXPERIMENTAL,
            "openmed.training.federated.round_manifest.v1",
            (
                "capability_requirements_digest",
                "cohort",
                "expected_metrics",
                "federation_ref",
                "optimizer",
                "previous_manifest_digest",
                "privacy",
                "protocol_profile_digest",
                "round_index",
                "schedule",
                "schema_version",
                "update_policy",
            ),
            "sha256:6efdd99421dd0724badded02ca7e013598a6618c7dc29d8b91aa2161a5f7e5fc",
        ),
        _family(
            "federated_round_schedule",
            "openmed.training.federated_schedule",
            FederatedSchemaRole.SCHEDULE,
            _STABLE,
            "openmed.training.federated_schedule.v1",
            (
                "boundaries",
                "maximum_duration_seconds",
                "schema_version",
            ),
            "sha256:c8674f91a3e2a50f2c625818c2ef0167dd4682d91d4e7f8ff150e4544278bdc1",
        ),
        _family(
            "federated_round_status",
            "openmed.training.federated_status",
            FederatedSchemaRole.EVIDENCE,
            _STABLE,
            "openmed.training.federated_status.v1",
            (
                "aggregate_digest_refs",
                "completed_participant_count",
                "completion_band",
                "minimum_group_size",
                "participant_count",
                "quorum_status",
                "reason_code",
                "schema_version",
                "state",
            ),
            "sha256:c6fbef827c09e9f13b8f526ee53eea60359c5d45a1fc2ac2110e8279fbac2f0d",
        ),
        _family(
            "federated_update_metadata",
            "openmed.training.federated_update_metadata",
            FederatedSchemaRole.UPDATE,
            _STABLE,
            "openmed.training.federated_update_metadata.v1",
            (
                "adapter_format",
                "clipped",
                "model_digest",
                "parameters",
                "schema_version",
                "total_elements",
                "update_digest",
            ),
            "sha256:b77ac8e8f78aa4374e18a5ab6faac5967bb44367ae721c8120bdded66cc32b73",
        ),
    ),
    runtimes=(
        FederatedRuntimeSupport(
            backend=FederatedTrainingBackend.COREML,
            adapter_formats=(FederatedAdapterFormat.DENSE,),
            update_dtypes=("float16", "float32"),
        ),
        FederatedRuntimeSupport(
            backend=FederatedTrainingBackend.MLX,
            adapter_formats=(FederatedAdapterFormat.DENSE,),
            update_dtypes=("bfloat16", "float16", "float32"),
        ),
        FederatedRuntimeSupport(
            backend=FederatedTrainingBackend.ONNX,
            adapter_formats=(FederatedAdapterFormat.DENSE,),
            update_dtypes=("float16", "float32"),
        ),
        FederatedRuntimeSupport(
            backend=FederatedTrainingBackend.TORCH,
            adapter_formats=(FederatedAdapterFormat.DENSE,),
            update_dtypes=("bfloat16", "float16", "float32", "float64"),
        ),
    ),
    cryptographic_primitives=tuple(FEDERATED_CRYPTOGRAPHIC_PRIMITIVES.values()),
    accountants=(
        FederatedAccountantSupport(
            schema_version=RDP_ACCOUNTANT_SCHEMA_VERSION,
            mechanisms=(FederatedMechanism.GAUSSIAN_DP_NOISE,),
        ),
    ),
)
"""The matrix this build supports. It declares no migrations yet."""


__all__ = [
    "DEFAULT_FEDERATED_COMPATIBILITY_MATRIX",
    "FEDERATED_COMPATIBILITY_MATRIX_SCHEMA_VERSION",
    "FEDERATED_COMPATIBILITY_REASON_CODES",
    "FEDERATED_MIGRATORS",
    "PROTOCOL_DECISION_SUBJECT",
    "RDP_ACCOUNTANT_SCHEMA_VERSION",
    "FederatedAccountantSupport",
    "FederatedCompatibilityError",
    "FederatedCompatibilityMatrix",
    "FederatedCompatibilityReport",
    "FederatedMajorVersionDecision",
    "FederatedMatrixAgreement",
    "FederatedMigrationDeclaration",
    "FederatedMigrationDirection",
    "FederatedRuntimeSupport",
    "FederatedSchemaFamily",
    "FederatedSchemaRole",
    "FederatedSchemaStability",
    "FederatedSchemaVersion",
    "check_artifact_import",
    "check_enrollment_compatibility",
    "compute_structure_digest",
    "detect_schema_drift",
    "federated_migration_registry",
    "federated_schema_fields",
    "federated_schema_structure",
    "migrate_federated_record",
    "negotiate_compatibility",
    "register_federated_migrations",
]
