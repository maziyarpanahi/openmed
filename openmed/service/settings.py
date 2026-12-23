"""Load and validate every OpenMed service setting through one loader.

:class:`ServiceSettings` reads each setting that the settings schema
(``openmed/core/settings.schema.json``) declares for the service from three
sources, parses and validates all of them in one pass, and returns a frozen,
sectioned snapshot:

1. the process environment, which always wins;
2. an optional JSON settings file named by ``OPENMED_SERVICE_SETTINGS_FILE``
   (or passed to :meth:`ServiceSettings.load`), mapping setting names to
   values;
3. mounted secret files named by the ``<NAME>_FILE`` companion of a
   credential setting, read with the rules of
   :mod:`openmed.service.secret_files`.

The loader also owns the remote MCP gateway security settings
(``OPENMED_MCP_AUTH_ENABLED`` and the other ``OPENMED_MCP_*`` names that
:mod:`openmed.service.security` declares), which form the ``security`` section.

Sections and fields are derived from the schema, so the environment-variable
reference and the loader cannot drift. A declaration's owning module names its
section (``openmed.service.runtime`` is the ``runtime`` section), and the
variable name without the ``OPENMED_SERVICE_`` prefix, and without a leading
section name, is its field: ``OPENMED_SERVICE_BATCH_MAX_SIZE`` is
``settings.runtime.batch_max_size`` and ``OPENMED_SERVICE_AUTH_ENABLED`` is
``settings.auth.enabled``.

Loading fails with :class:`ServiceSettingsError` when a value does not parse or
breaks its declared bounds, when an ``OPENMED_SERVICE_*`` name is not declared
anywhere in the schema, when two settings conflict, or when a secret file
cannot be used. The error lists every problem as a setting name and a fixed
reason code. It never repeats a value, a file path or file contents.

Example:
    >>> settings = ServiceSettings.load({"OPENMED_SERVICE_BATCH_MAX_SIZE": "16"})
    >>> settings.runtime.batch_max_size
    16
    >>> settings.is_set("OPENMED_SERVICE_BATCH_MAX_SIZE")
    True
"""

from __future__ import annotations

import difflib
import ipaddress
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Optional, Union
from urllib.parse import urlsplit

from openmed.core.errors import LegacyRootedError
from openmed.core.settings_registry import (
    SECTION_SERVICE,
    SettingDeclaration,
    declared_setting_names,
    setting_declarations,
)

from .keep_alive import parse_keep_alive
from .secret_files import (
    CREDENTIAL_SETTINGS,
    PROFILE_ENV_VAR,
    SecretSourceError,
    is_production_profile,
    read_secret_file,
    resolve_secret,
    secret_file_setting,
)

SERVICE_SETTING_PREFIX = "OPENMED_SERVICE_"
SETTINGS_FILE_ENV_VAR = "OPENMED_SERVICE_SETTINGS_FILE"
MAX_SETTINGS_FILE_BYTES = 1024 * 1024

#: Largest accepted secret file for credentials that hold key sets.
MAX_CREDENTIAL_SET_FILE_BYTES = 1024 * 1024
_SECRET_FILE_LIMITS = {
    "OPENMED_SERVICE_AUTH_API_KEYS": MAX_CREDENTIAL_SET_FILE_BYTES,
    "OPENMED_SERVICE_AUTH_JWKS": MAX_CREDENTIAL_SET_FILE_BYTES,
}

SOURCE_DEFAULT = "default"
SOURCE_ENVIRONMENT = "environment"
SOURCE_SETTINGS_FILE = "settings_file"
SOURCE_SECRET_FILE = "secret_file"

UNKNOWN_SETTING = "unknown_setting"
INVALID_SETTING_NAME = "invalid_setting_name"
INVALID_VALUE = "invalid_value"
CONFLICTING_SETTINGS = "conflicting_settings"
MISSING_REQUIRED_SETTING = "missing_required_setting"
NOT_ALLOWED_IN_SETTINGS_FILE = "not_allowed_in_settings_file"
SETTINGS_FILE_INVALID = "settings_file_invalid"

#: Reason codes a :class:`SettingIssue` can carry. Secret-file failures reuse
#: the codes of :mod:`openmed.service.secret_files`.
SETTING_ISSUE_CODES = frozenset(
    {
        UNKNOWN_SETTING,
        INVALID_SETTING_NAME,
        INVALID_VALUE,
        CONFLICTING_SETTINGS,
        MISSING_REQUIRED_SETTING,
        NOT_ALLOWED_IN_SETTINGS_FILE,
        SETTINGS_FILE_INVALID,
    }
)

_IDENTIFIER_RE = re.compile(r"OPENMED_[A-Z0-9_]*[A-Z0-9]")
_FIELD_RE = re.compile(r"[a-z][a-z0-9_]*")
_MAX_REPORTED_NAME = 128
_BOOLEAN_CHOICES = {
    "true": True,
    "1": True,
    "yes": True,
    "on": True,
    "enabled": True,
    "false": False,
    "0": False,
    "no": False,
    "off": False,
    "disabled": False,
}
_BYTE_SIZE_PATTERN = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[a-zA-Z]+)?\s*$"
)
_BYTE_SIZE_MULTIPLIERS = {
    None: 1,
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "k": 1_000,
    "kb": 1_000,
    "m": 1_000_000,
    "mb": 1_000_000,
    "g": 1_000_000_000,
    "gb": 1_000_000_000,
    "ki": 1024,
    "kib": 1024,
    "mi": 1024**2,
    "mib": 1024**2,
    "gi": 1024**3,
    "gib": 1024**3,
}
_SECTION_RESERVED = frozenset({"name", "fields", "setting_name", "to_dict"})
_SETTINGS_RESERVED = frozenset(
    {
        "defaults",
        "is_set",
        "load",
        "profile",
        "secret",
        "section",
        "sections",
        "source",
        "to_safe_dict",
        "value",
    }
)


@dataclass(frozen=True, slots=True)
class SettingIssue:
    """One reason a service setting was rejected, without its value.

    Attributes:
        name: Setting the issue is about, or ``invalid_setting_name`` when an
            unknown name is not a plain ``OPENMED_*`` identifier.
        code: Fixed reason code, one of :data:`SETTING_ISSUE_CODES` or a
            secret-file code from :mod:`openmed.service.secret_files`.
        related: Declared setting the issue depends on, for conflicts and
            missing companions.
        suggestion: Closest declared setting name for an unknown name.
    """

    name: str
    code: str
    related: Optional[str] = None
    suggestion: Optional[str] = None

    def to_dict(self) -> dict[str, str]:
        """Return the issue as a JSON-ready mapping of names and codes."""

        result = {"name": self.name, "code": self.code}
        if self.related is not None:
            result["related"] = self.related
        if self.suggestion is not None:
            result["suggestion"] = self.suggestion
        return result

    def describe(self) -> str:
        """Return a one-line, value-free description of the issue."""

        details = self.code
        if self.related is not None:
            details += f" with {self.related}"
        if self.suggestion is not None:
            details += f"; did you mean {self.suggestion}?"
        return f"{self.name} ({details})"


class ServiceSettingsError(ValueError, LegacyRootedError):
    """Raised when the service settings cannot be loaded.

    The message and :attr:`issues` carry setting names and reason codes only.
    The original parsing error is never chained, so no value reaches a
    traceback either.

    Attributes:
        issues: Every problem found, sorted by setting name.
    """

    def __init__(self, issues: Iterable[SettingIssue]) -> None:
        self.issues = tuple(sorted(issues, key=_issue_sort_key))
        summary = "; ".join(issue.describe() for issue in self.issues)
        super().__init__(f"Invalid service settings: {summary}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.issues,))


class SecretValue:
    """A secret setting value whose ``repr`` and ``str`` never show it."""

    __slots__ = ("_value",)

    def __init__(self, value: Any) -> None:
        object.__setattr__(self, "_value", value)

    def reveal(self) -> Any:
        """Return the parsed secret value."""

        return self._value

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("SecretValue is read-only")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SecretValue):
            return NotImplemented
        return self._value == other._value

    def __hash__(self) -> int:
        return hash(type(self))

    def __repr__(self) -> str:
        return "SecretValue(<redacted>)"

    __str__ = __repr__

    def __reduce__(self) -> Any:
        raise TypeError("secret setting values cannot be pickled")


@dataclass(frozen=True, slots=True)
class SettingField:
    """Where one declared setting lives in :class:`ServiceSettings`.

    Attributes:
        name: Environment variable name.
        section: Section name, the last component of the owning module.
        field: Attribute name inside the section.
        declaration: The schema declaration of the setting.
    """

    name: str
    section: str
    field: str
    declaration: SettingDeclaration


class ServiceSettingsSection:
    """Read-only view of the settings one module owns.

    Fields are attributes: ``section.batch_max_size``. Secret fields return a
    :class:`SecretValue` (or ``None`` when unset).
    """

    __slots__ = ("_name", "_fields", "_values")

    def __init__(
        self,
        name: str,
        fields: Mapping[str, SettingField],
        values: Mapping[str, Any],
    ) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_fields", MappingProxyType(dict(fields)))
        object.__setattr__(self, "_values", values)

    @property
    def name(self) -> str:
        """Return the section name."""

        return self._name

    @property
    def fields(self) -> tuple[str, ...]:
        """Return the field names of the section, sorted."""

        return tuple(sorted(self._fields))

    def setting_name(self, field: str) -> str:
        """Return the environment variable behind ``field``.

        Raises:
            AttributeError: If the section has no such field.
        """

        try:
            return self._fields[field].name
        except KeyError:
            raise AttributeError(
                f"service settings section {self._name!r} has no field {field!r}"
            ) from None

    def to_dict(self) -> dict[str, Any]:
        """Return every field with its value, secrets kept as SecretValue."""

        return {
            field: self._values[item.name]
            for field, item in sorted(self._fields.items())
        }

    def __getattr__(self, field: str) -> Any:
        if field.startswith("_"):
            raise AttributeError(field)
        return self._values[self.setting_name(field)]

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("service settings are read-only")

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *self._fields})

    def __repr__(self) -> str:
        return f"ServiceSettingsSection({self._name!r}, fields={len(self._fields)})"


class ServiceSettings:
    """Frozen, validated snapshot of every service setting.

    Build one with :meth:`load`. Read a section as an attribute
    (``settings.runtime``, ``settings.auth``) and a field on it
    (``settings.runtime.batch_max_size``), or read by variable name with
    :meth:`value`. :meth:`is_set` tells an explicit value from a default, and
    :meth:`has_value` also tells a blank value from a configured one.
    """

    __slots__ = ("_values", "_sources", "_profile", "_blank")

    def __init__(
        self,
        values: Mapping[str, Any],
        sources: Mapping[str, str],
        *,
        profile: Optional[str] = None,
        blank: Iterable[str] = (),
    ) -> None:
        names = {item.name for item in setting_fields()}
        blank_names = frozenset(blank)
        if (
            set(values) != names
            or not set(sources) <= names
            or not blank_names <= set(sources)
        ):
            raise ValueError("service settings must cover every declared setting")
        object.__setattr__(self, "_values", MappingProxyType(dict(values)))
        object.__setattr__(self, "_sources", MappingProxyType(dict(sources)))
        object.__setattr__(self, "_profile", profile)
        object.__setattr__(self, "_blank", blank_names)

    @classmethod
    def load(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        settings_file: Union[str, os.PathLike[str], None] = None,
    ) -> "ServiceSettings":
        """Load, parse and validate every service setting.

        Args:
            environ: Environment mapping; defaults to :data:`os.environ`. It
                is read once, so later changes do not affect the snapshot.
            settings_file: JSON settings file to read. Defaults to the path in
                ``OPENMED_SERVICE_SETTINGS_FILE``; without either, no file is
                read.

        Returns:
            The validated settings.

        Raises:
            ServiceSettingsError: If any setting is unknown, invalid, in
                conflict with another one, or names an unusable secret file.
        """

        snapshot = dict(os.environ if environ is None else environ)
        issues = list(_unknown_environment_names(snapshot))
        raw: dict[str, str] = {}
        sources: dict[str, str] = {}

        path = settings_file
        if path is None:
            configured = snapshot.get(SETTINGS_FILE_ENV_VAR)
            path = configured if configured and configured.strip() else None
        if path is not None:
            file_values, file_issues = _read_settings_file(path)
            issues.extend(file_issues)
            for name, text in file_values.items():
                raw[name] = text
                sources[name] = SOURCE_SETTINGS_FILE
        for item in setting_fields():
            if item.name in snapshot:
                raw[item.name] = snapshot[item.name]
                sources[item.name] = SOURCE_ENVIRONMENT

        values: dict[str, Any] = {}
        for item in setting_fields():
            value, issue = _parse_field(item, raw.get(item.name))
            if issue is not None:
                issues.append(issue)
            values[item.name] = value
            if value is None and item.declaration.secret:
                sources.pop(item.name, None)

        enforce_permissions = is_production_profile(snapshot)
        for name in _credential_names():
            companion = secret_file_setting(name)
            secret, issue = _resolve_credential(
                name,
                inline=snapshot.get(name),
                file_path=values.get(companion),
                enforce_permissions=enforce_permissions,
            )
            if issue is not None:
                issues.append(issue)
                continue
            if secret is None:
                continue
            if values.get(companion) is not None:
                parsed, parse_issue = _parse_field(
                    setting_field(name), secret, reported_name=companion
                )
                if parse_issue is not None:
                    issues.append(parse_issue)
                    continue
                values[name] = parsed
                sources[name] = SOURCE_SECRET_FILE

        blank = {
            name
            for name, text in raw.items()
            if name in sources and sources[name] != SOURCE_SECRET_FILE
            if not text.strip()
        }
        configured = {
            name: source for name, source in sources.items() if name not in blank
        }
        issues.extend(_cross_field_issues(values, configured))
        if issues:
            raise ServiceSettingsError(_deduplicate(issues))
        return cls(values, sources, profile=snapshot.get(PROFILE_ENV_VAR), blank=blank)

    @classmethod
    def defaults(cls) -> "ServiceSettings":
        """Return the settings that apply when nothing is configured."""

        return cls.load({})

    @property
    def profile(self) -> Optional[str]:
        """Return the raw ``OPENMED_PROFILE`` value seen at load, if any."""

        return self._profile

    @property
    def sections(self) -> Mapping[str, ServiceSettingsSection]:
        """Return every section by name."""

        return MappingProxyType(
            {name: self.section(name) for name in sorted(_section_fields())}
        )

    def section(self, name: str) -> ServiceSettingsSection:
        """Return one section.

        Raises:
            AttributeError: If no section has that name.
        """

        try:
            fields = _section_fields()[name]
        except KeyError:
            raise AttributeError(f"no service settings section {name!r}") from None
        return ServiceSettingsSection(name, fields, self._values)

    def value(self, name: str) -> Any:
        """Return the parsed value of one setting by variable name.

        Secret settings return a :class:`SecretValue` or ``None``.

        Raises:
            KeyError: If the loader does not own ``name``.
        """

        setting_field(name)
        return self._values[name]

    def secret(self, name: str) -> Any:
        """Return the revealed value of a secret setting, or ``None``.

        Raises:
            KeyError: If ``name`` is not a secret setting the loader owns.
        """

        if not setting_field(name).declaration.secret:
            raise KeyError(f"not a secret service setting: {name!r}")
        value = self._values[name]
        return None if value is None else value.reveal()

    def is_set(self, name: str) -> bool:
        """Return whether ``name`` was configured explicitly, even as blank."""

        setting_field(name)
        return name in self._sources

    def has_value(self, name: str) -> bool:
        """Return whether ``name`` was configured with a non-blank value.

        4.x treated a blank value as unset wherever a default is derived from
        another setting or from the profile; use this check there.
        """

        setting_field(name)
        return name in self._sources and name not in self._blank

    def source(self, name: str) -> str:
        """Return where the value of ``name`` came from.

        Returns:
            ``environment``, ``settings_file``, ``secret_file`` or
            ``default``.
        """

        setting_field(name)
        return self._sources.get(name, SOURCE_DEFAULT)

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-ready view that is safe to log or display.

        Secret values and file paths are omitted; their names appear under
        ``redacted`` when they are set. URL values keep only their scheme,
        host and port.

        Returns:
            ``{"sections": {section: {field: value}}, "sources": {name:
            source}, "redacted": [names]}``. ``sources`` lists explicitly set
            settings only.
        """

        sections: dict[str, dict[str, Any]] = {}
        redacted: list[str] = []
        for item in setting_fields():
            declaration = item.declaration
            value = self._values[item.name]
            if declaration.secret or declaration.env_format == "path":
                if value is not None:
                    redacted.append(item.name)
                continue
            if declaration.env_format == "url" and isinstance(value, str):
                value = _url_origin(value)
            sections.setdefault(item.section, {})[item.field] = _thaw(value)
        return {
            "sections": {name: sections[name] for name in sorted(sections)},
            "sources": dict(sorted(self._sources.items())),
            "redacted": sorted(redacted),
        }

    def __getattr__(self, name: str) -> ServiceSettingsSection:
        if name.startswith("_"):
            raise AttributeError(name)
        return self.section(name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("service settings are read-only")

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *_section_fields()})

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ServiceSettings):
            return NotImplemented
        return (
            dict(self._values) == dict(other._values)
            and dict(self._sources) == dict(other._sources)
            and self._profile == other._profile
            and self._blank == other._blank
        )

    def __hash__(self) -> int:
        return hash((type(self), tuple(sorted(self._sources.items()))))

    def __repr__(self) -> str:
        return (
            f"ServiceSettings(settings={len(self._values)}, set={len(self._sources)})"
        )


def setting_fields(
    declarations: Optional[Iterable[SettingDeclaration]] = None,
) -> tuple[SettingField, ...]:
    """Return every setting the loader owns, sorted by variable name.

    Args:
        declarations: Declarations to map instead of the installed schema,
            for tools such as the settings reference renderer that read
            another schema file. Declarations the loader does not own are
            skipped.

    Returns:
        One :class:`SettingField` per declaration of the ``service`` schema
        section and per remote MCP gateway security setting.

    Raises:
        RuntimeError: If two declarations map to the same section field.
    """

    if declarations is None:
        return _cached_fields()
    return _fields_for(_owned_declarations(declarations))


def setting_field(name: str) -> SettingField:
    """Return the field of one setting the loader owns.

    Raises:
        KeyError: If the loader does not own ``name``.
    """

    try:
        return _cached_field_index()[name]
    except KeyError:
        raise KeyError(f"undeclared service setting: {name!r}") from None


def parse_setting_value(name: str, raw_value: Optional[str]) -> Any:
    """Parse and validate one raw setting string as the loader would.

    Args:
        name: Variable name of a setting the loader owns.
        raw_value: Raw string, or ``None`` when unset.

    Returns:
        The parsed value, or the declared default when unset or blank.

    Raises:
        KeyError: If the loader does not own ``name``.
        ServiceSettingsError: If the value is invalid. The error names the
            setting only.
    """

    value, issue = _parse_field(setting_field(name), raw_value)
    if issue is not None:
        raise ServiceSettingsError([issue])
    return value.reveal() if isinstance(value, SecretValue) else value


def parse_byte_size(raw_value: str) -> int:
    """Parse a byte count or a size such as ``512MiB`` into bytes.

    Bare numbers are bytes. Decimal (``KB``, ``MB``, ``GB``) and binary
    (``KiB``, ``MiB``, ``GiB``) units are accepted, case-insensitively.

    Raises:
        ValueError: If the text is not a size. The message never repeats it.
    """

    match = _BYTE_SIZE_PATTERN.match(raw_value)
    if match is None:
        raise ValueError("byte size must be a byte count or a size like '512MiB'")
    unit = match.group("unit")
    multiplier = _BYTE_SIZE_MULTIPLIERS.get(unit.lower() if unit else None)
    if multiplier is None:
        raise ValueError("byte size has an unsupported unit")
    return int(float(match.group("value")) * multiplier)


def check_service_settings(environ: Mapping[str, str]) -> list[SettingIssue]:
    """Check settings offline without opening any configured file.

    This is the check behind ``openmed config service-check``: it parses and
    validates every environment value, reports unknown ``OPENMED_SERVICE_*``
    names and conflicts between settings, and treats a configured secret
    file as present without reading it. The settings file is not read.

    Args:
        environ: Environment mapping to check.

    Returns:
        Issues sorted by setting name; empty when the environment is valid.
    """

    snapshot = dict(environ)
    issues = list(_unknown_environment_names(snapshot))
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for item in setting_fields():
        value, issue = _parse_field(item, snapshot.get(item.name))
        if issue is not None:
            issues.append(issue)
        values[item.name] = value
        # Cross-field rules see only non-blank values, as in ``load``.
        if _is_set(snapshot.get(item.name)) and not (
            item.declaration.secret and value is None
        ):
            sources[item.name] = SOURCE_ENVIRONMENT
    for name in _credential_names():
        companion = secret_file_setting(name)
        if values.get(companion) is None:
            continue
        if _is_set(snapshot.get(name)):
            issues.append(SettingIssue(companion, "secret_source_conflict"))
            continue
        values[name] = SecretValue(None)
        sources[name] = SOURCE_SECRET_FILE
    issues.extend(_cross_field_issues(values, sources))
    return sorted(_deduplicate(issues), key=_issue_sort_key)


# -- cross-field rules ----------------------------------------------------------

#: A rule receives every parsed value and the sources of the settings that were
#: configured with a non-blank value; a blank value counts as unset here.
CrossFieldRule = Callable[
    [Mapping[str, Any], Mapping[str, str]], Iterator[SettingIssue]
]


def _batch_watermarks(
    values: Mapping[str, Any], sources: Mapping[str, str]
) -> Iterator[SettingIssue]:
    low = "OPENMED_SERVICE_BATCH_LOW_WATERMARK"
    high = "OPENMED_SERVICE_BATCH_HIGH_WATERMARK"
    queue = "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE"
    if low not in sources or not _all_int(values, low, high, queue):
        return
    effective_high = values[high] if high in sources else values[queue]
    if values[low] >= effective_high:
        yield SettingIssue(low, CONFLICTING_SETTINGS, related=high)


def _bulk_job_bounds(
    values: Mapping[str, Any], sources: Mapping[str, str]
) -> Iterator[SettingIssue]:
    running = "OPENMED_SERVICE_BULK_MAX_RUNNING_JOBS"
    retained = "OPENMED_SERVICE_BULK_MAX_RETAINED_JOBS"
    if _all_int(values, running, retained) and values[running] > values[retained]:
        yield SettingIssue(running, CONFLICTING_SETTINGS, related=retained)


def _shadow_model(
    values: Mapping[str, Any], sources: Mapping[str, str]
) -> Iterator[SettingIssue]:
    rate = values.get("OPENMED_SERVICE_SHADOW_SAMPLE_RATE")
    model = values.get("OPENMED_SERVICE_SHADOW_MODEL")
    if isinstance(rate, float) and rate > 0 and not model:
        yield SettingIssue(
            "OPENMED_SERVICE_SHADOW_SAMPLE_RATE",
            MISSING_REQUIRED_SETTING,
            related="OPENMED_SERVICE_SHADOW_MODEL",
        )


_AUTH_ENABLED = "OPENMED_SERVICE_AUTH_ENABLED"
_AUTH_CREDENTIALS = (
    "OPENMED_SERVICE_AUTH_API_KEYS",
    "OPENMED_SERVICE_AUTH_API_KEYS_FILE",
    "OPENMED_SERVICE_AUTH_JWKS",
    "OPENMED_SERVICE_AUTH_JWKS_FILE",
)
_MTLS_ENABLED = "OPENMED_SERVICE_MTLS_ENABLED"
_MTLS_CA_BUNDLE = "OPENMED_SERVICE_MTLS_CA_BUNDLE"
_MTLS_CLIENT_CERT_HEADER = "OPENMED_SERVICE_MTLS_CLIENT_CERT_HEADER"
_MTLS_TRUSTED_PROXIES = "OPENMED_SERVICE_MTLS_TRUSTED_PROXIES"


def _auth_credentials(
    values: Mapping[str, Any], sources: Mapping[str, str]
) -> Iterator[SettingIssue]:
    # Authentication needs an API key, JWKS or client-certificate source. A
    # credential file that fails to load is reported on its own.
    if values.get(_AUTH_ENABLED) is not True or values.get(_MTLS_ENABLED) is True:
        return
    if any(values.get(name) is not None for name in _AUTH_CREDENTIALS):
        return
    yield SettingIssue(
        _AUTH_ENABLED,
        MISSING_REQUIRED_SETTING,
        related="OPENMED_SERVICE_AUTH_API_KEYS",
    )


def _mtls_sources(
    values: Mapping[str, Any], sources: Mapping[str, str]
) -> Iterator[SettingIssue]:
    if values.get(_MTLS_ENABLED) is not True:
        return
    if not values.get(_MTLS_CA_BUNDLE):
        yield SettingIssue(
            _MTLS_CA_BUNDLE, MISSING_REQUIRED_SETTING, related=_MTLS_ENABLED
        )
    if values.get(_MTLS_CLIENT_CERT_HEADER) and not values.get(_MTLS_TRUSTED_PROXIES):
        yield SettingIssue(
            _MTLS_TRUSTED_PROXIES,
            MISSING_REQUIRED_SETTING,
            related=_MTLS_CLIENT_CERT_HEADER,
        )


_CROSS_FIELD_RULES: tuple[CrossFieldRule, ...] = (
    _auth_credentials,
    _batch_watermarks,
    _bulk_job_bounds,
    _mtls_sources,
    _shadow_model,
)


# -- per-setting checks beyond the schema ------------------------------------------


def _accept(_: Any) -> bool:
    return True


def _ip_networks(value: Any) -> bool:
    for entry in value:
        ipaddress.ip_network(entry, strict=False)  # raises ValueError
    return True


def _key_value_pairs(value: Any) -> bool:
    """Accept comma-separated ``key=value`` entries, as OTLP headers use."""
    for item in str(value).split(","):
        key, separator, _ = item.strip().partition("=")
        if item.strip() and not (separator and key.strip()):
            return False
    return True


#: Checks that the schema cannot express, keyed by setting name. Each returns
#: ``False`` or raises ``ValueError`` for an invalid parsed value.
_VALUE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "OPENMED_SERVICE_OTLP_HEADERS": _key_value_pairs,
    "OPENMED_SERVICE_TRUSTED_PROXIES": _ip_networks,
    _MTLS_TRUSTED_PROXIES: _ip_networks,
}


def _cross_field_issues(
    values: Mapping[str, Any], sources: Mapping[str, str]
) -> list[SettingIssue]:
    issues: list[SettingIssue] = []
    for rule in _CROSS_FIELD_RULES:
        issues.extend(rule(values, sources))
    return issues


# -- parsing ------------------------------------------------------------------------


def _parse_field(
    item: SettingField,
    raw_value: Optional[str],
    *,
    reported_name: Optional[str] = None,
) -> tuple[Any, Optional[SettingIssue]]:
    declaration = item.declaration
    if raw_value is None:
        return _default(declaration), None
    try:
        value = _parse_text(declaration, raw_value)
        # ``None`` only comes from a blank value of a setting without a default.
        valid = value is None or (
            _validator(item.name).is_valid(value)
            and _VALUE_CHECKS.get(item.name, _accept)(value)
        )
    except (ValueError, TypeError, OverflowError, RecursionError):
        valid = False
    if not valid:
        return _default(declaration), SettingIssue(
            reported_name or item.name, INVALID_VALUE
        )
    if declaration.secret:
        return (None if value is None else SecretValue(_freeze(value))), None
    return _freeze(value), None


def _default(declaration: SettingDeclaration) -> Any:
    if declaration.secret or not declaration.has_default:
        return None
    return declaration.default


def _parse_text(declaration: SettingDeclaration, raw_value: str) -> Any:
    if not isinstance(raw_value, str):
        raise TypeError("setting values are text")
    value = raw_value.strip()
    if declaration.env_format == "csv" and (value or declaration.nullable):
        # A blank list setting that may be unset is an explicit empty list.
        return [part.strip() for part in value.split(",") if part.strip()]
    if not value:
        return _thaw(_default(declaration))
    if declaration.env_format == "json":
        return json.loads(value, parse_constant=_reject_constant)
    if declaration.env_format == "duration":
        return parse_keep_alive(value)
    if declaration.env_format == "byte-size":
        return parse_byte_size(value)
    if declaration.env_format == "url":
        endpoint = urlsplit(value)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
            raise ValueError("url setting must be an http or https URL")
    if "boolean" in declaration.types:
        choice = _BOOLEAN_CHOICES.get(value.lower())
        if choice is None:
            raise ValueError("boolean setting is not a boolean")
        return choice
    if "integer" in declaration.types:
        if not re.fullmatch(r"[+-]?[0-9]+", value):
            raise ValueError("integer setting is not an integer")
        return int(value)
    if "number" in declaration.types:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("number setting is not finite")
        return number
    return _declared_spelling(declaration, value)


def _declared_spelling(declaration: SettingDeclaration, value: str) -> str:
    """Match a declared string choice case-insensitively, as 4.x modules did."""
    folded = value.casefold()
    for choice in declaration.json_schema().get("enum", ()):
        if isinstance(choice, str) and choice.casefold() == folded:
            return choice
    return value


def _reject_constant(_: str) -> None:
    raise ValueError("JSON settings must not contain NaN or Infinity")


def _resolve_credential(
    name: str,
    *,
    inline: Optional[str],
    file_path: Optional[str],
    enforce_permissions: bool,
) -> tuple[Optional[str], Optional[SettingIssue]]:
    try:
        secret = resolve_secret(
            name,
            inline=inline,
            file_path=file_path,
            max_bytes=_SECRET_FILE_LIMITS.get(name, 64 * 1024),
            enforce_permissions=enforce_permissions,
        )
    except SecretSourceError as exc:
        return None, SettingIssue(exc.setting, exc.code)
    return secret, None


# -- settings file ------------------------------------------------------------------


def _read_settings_file(
    path: Union[str, os.PathLike[str]],
) -> tuple[dict[str, str], list[SettingIssue]]:
    try:
        text = read_secret_file(
            os.fspath(path),
            setting=SETTINGS_FILE_ENV_VAR,
            max_bytes=MAX_SETTINGS_FILE_BYTES,
            enforce_permissions=False,
        )
    except (SecretSourceError, TypeError) as exc:
        code = exc.code if isinstance(exc, SecretSourceError) else INVALID_VALUE
        return {}, [SettingIssue(SETTINGS_FILE_ENV_VAR, code)]
    document: Any
    try:
        document = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        document = None
    if not isinstance(document, dict):
        return {}, [SettingIssue(SETTINGS_FILE_ENV_VAR, SETTINGS_FILE_INVALID)]

    values: dict[str, str] = {}
    issues: list[SettingIssue] = []
    index = _cached_field_index()
    for name, value in document.items():
        item = index.get(name)
        if item is None:
            issues.append(_unknown_name_issue(name))
            continue
        if name == SETTINGS_FILE_ENV_VAR or item.declaration.secret:
            issues.append(SettingIssue(name, NOT_ALLOWED_IN_SETTINGS_FILE))
            continue
        if value is None:
            continue
        text = _file_value_text(item.declaration, value)
        if text is None:
            issues.append(SettingIssue(name, INVALID_VALUE))
            continue
        values[name] = text
    return values, issues


def _file_value_text(declaration: SettingDeclaration, value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else None
    if declaration.env_format == "json":
        return json.dumps(value)
    if declaration.env_format == "csv" and isinstance(value, list):
        if all(isinstance(part, str) and "," not in part for part in value):
            return ",".join(value)
    return None


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("settings file repeats a key")
        result[key] = value
    return result


# -- names ------------------------------------------------------------------------


def _unknown_environment_names(snapshot: Mapping[str, str]) -> Iterator[SettingIssue]:
    declared = _all_declared_names()
    for name in snapshot:
        if (
            isinstance(name, str)
            and name.startswith(SERVICE_SETTING_PREFIX)
            and name not in declared
        ):
            yield _unknown_name_issue(name)


def _unknown_name_issue(name: Any) -> SettingIssue:
    if (
        not isinstance(name, str)
        or len(name) > _MAX_REPORTED_NAME
        or not _IDENTIFIER_RE.fullmatch(name)
    ):
        # A key may contain arbitrary text. Only echo safe setting names.
        return SettingIssue(INVALID_SETTING_NAME, UNKNOWN_SETTING)
    matches = difflib.get_close_matches(
        name, sorted(_cached_field_index()), n=1, cutoff=0.8
    )
    return SettingIssue(
        name, UNKNOWN_SETTING, suggestion=matches[0] if matches else None
    )


def _section_and_field(declaration: SettingDeclaration) -> tuple[str, str]:
    section = declaration.module.rsplit(".", 1)[-1]
    stem = declaration.name
    for prefix in (SERVICE_SETTING_PREFIX, "OPENMED_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    stem = stem.lower()
    section_prefix = f"{section}_"
    if stem.startswith(section_prefix) and len(stem) > len(section_prefix):
        stem = stem[len(section_prefix) :]
    return section, stem


def _owned_declarations(
    declarations: Iterable[SettingDeclaration],
) -> tuple[SettingDeclaration, ...]:
    # The MCP gateway security settings are read by the service security
    # module, so the loader owns them too; the MCP server's own transport
    # settings stay with the server.
    return tuple(
        declaration
        for declaration in declarations
        if declaration.section == SECTION_SERVICE
        or (
            declaration.section == _SECTION_MCP
            and declaration.module == _GATEWAY_SECURITY_MODULE
        )
    )


_SECTION_MCP = "mcp"
_GATEWAY_SECURITY_MODULE = "openmed.service.security"


@lru_cache(maxsize=1)
def _cached_fields() -> tuple[SettingField, ...]:
    return _fields_for(_owned_declarations(setting_declarations()))


def _fields_for(
    declarations: Iterable[SettingDeclaration],
) -> tuple[SettingField, ...]:
    fields = []
    seen: dict[tuple[str, str], str] = {}
    for declaration in sorted(declarations, key=lambda item: item.name):
        section, field = _section_and_field(declaration)
        if (
            not _FIELD_RE.fullmatch(section)
            or not _FIELD_RE.fullmatch(field)
            or section in _SETTINGS_RESERVED
            or field in _SECTION_RESERVED
            or (section, field) in seen
        ):
            raise RuntimeError(f"{declaration.name} has no unique settings field")
        seen[(section, field)] = declaration.name
        fields.append(SettingField(declaration.name, section, field, declaration))
    return tuple(fields)


@lru_cache(maxsize=1)
def _cached_field_index() -> Mapping[str, SettingField]:
    return MappingProxyType({item.name: item for item in _cached_fields()})


@lru_cache(maxsize=1)
def _section_fields() -> Mapping[str, Mapping[str, SettingField]]:
    sections: dict[str, dict[str, SettingField]] = {}
    for item in _cached_fields():
        sections.setdefault(item.section, {})[item.field] = item
    return MappingProxyType(
        {name: MappingProxyType(fields) for name, fields in sections.items()}
    )


@lru_cache(maxsize=1)
def _all_declared_names() -> frozenset[str]:
    return declared_setting_names()


@lru_cache(maxsize=1)
def _credential_names() -> tuple[str, ...]:
    index = _cached_field_index()
    return tuple(
        name
        for name in CREDENTIAL_SETTINGS
        if name in index and secret_file_setting(name) in index
    )


@lru_cache(maxsize=None)
def _validator(name: str) -> Any:
    from jsonschema import Draft202012Validator

    return Draft202012Validator(setting_field(name).declaration.json_schema())


# -- helpers ----------------------------------------------------------------------


def _all_int(values: Mapping[str, Any], *names: str) -> bool:
    return all(
        isinstance(values.get(name), int) and not isinstance(values.get(name), bool)
        for name in names
    )


def _is_set(value: Optional[str]) -> bool:
    return value is not None and bool(value.strip())


def _url_origin(value: str) -> str:
    endpoint = urlsplit(value)
    host = endpoint.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = endpoint.port
    except ValueError:
        port = None
    return f"{endpoint.scheme}://{host}" + (f":{port}" if port is not None else "")


def _issue_sort_key(issue: SettingIssue) -> tuple[str, str]:
    return (issue.name, issue.code)


def _deduplicate(issues: Iterable[SettingIssue]) -> list[SettingIssue]:
    return list(dict.fromkeys(issues))


def _freeze(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    return value


def plain_value(value: Any) -> Any:
    """Return a mutable copy of a frozen setting value.

    Settings hold lists as tuples and objects as read-only mappings. Use this
    to hand a JSON value, such as a revealed credential document, to code that
    expects plain lists and dictionaries.

    Args:
        value: A value read from :class:`ServiceSettings`.

    Returns:
        The same data with tuples as lists and mappings as dictionaries.
    """
    return _thaw(value)


def declared_setting_text(
    name: str, environ: Optional[Mapping[str, str]] = None
) -> Optional[str]:
    """Return the raw environment text of one declared setting.

    Service code reads a loaded :class:`ServiceSettings`. This helper is the
    one exception, for the few values read per call from the live environment:
    the request text cap that request validators consult outside an app, and
    the request-byte limit of a surface that declares its own setting name,
    such as the privacy proxy. The caller parses the text.

    Args:
        name: A setting declared anywhere in the settings schema.
        environ: Environment mapping; defaults to :data:`os.environ`.

    Returns:
        The raw text, or ``None`` when the setting is unset.

    Raises:
        KeyError: If the schema does not declare ``name``.
    """
    if name not in declared_setting_names():
        raise KeyError(f"undeclared setting: {name!r}")
    source = os.environ if environ is None else environ
    return source.get(name)


__all__ = [
    "CONFLICTING_SETTINGS",
    "INVALID_SETTING_NAME",
    "INVALID_VALUE",
    "MAX_SETTINGS_FILE_BYTES",
    "MISSING_REQUIRED_SETTING",
    "NOT_ALLOWED_IN_SETTINGS_FILE",
    "SERVICE_SETTING_PREFIX",
    "SETTINGS_FILE_ENV_VAR",
    "SETTINGS_FILE_INVALID",
    "SETTING_ISSUE_CODES",
    "SOURCE_DEFAULT",
    "SOURCE_ENVIRONMENT",
    "SOURCE_SECRET_FILE",
    "SOURCE_SETTINGS_FILE",
    "SecretValue",
    "ServiceSettings",
    "ServiceSettingsError",
    "ServiceSettingsSection",
    "SettingField",
    "SettingIssue",
    "UNKNOWN_SETTING",
    "check_service_settings",
    "declared_setting_text",
    "parse_byte_size",
    "parse_setting_value",
    "plain_value",
    "setting_field",
    "setting_fields",
]
