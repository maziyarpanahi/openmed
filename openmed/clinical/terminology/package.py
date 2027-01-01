"""Versioned, content-free metadata for a caller-supplied vocabulary package."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import date, datetime
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from openmed.clinical.grounding import snapshot_cache, vocab
from openmed.clinical.terminology import provenance
from openmed.core.iso_temporal import parse_iso_date
from openmed.core.locale_tag import normalize_locale_tags
from openmed.core.schemas.contract_registry import (
    SchemaContract,
    SchemaContractRegistry,
)

_VERSION = "1.0.0"
_SCHEMA = "vocabulary_package.schema.json"
_LICENSE_CLASSES = ("public_domain", "open_terms", "user_licensed")
_ROLES = {"concepts", "hierarchy", "properties", "designations"}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
_KEY = re.compile(r"[a-z][a-z0-9-]{0,63}")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DIGEST = re.compile(r"[a-f0-9]{64}")


def _require(condition: bool, field_name: str) -> None:
    if not condition:
        raise ValueError(f"invalid vocabulary package manifest field: {field_name}")


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _path(value: object) -> str:
    if not isinstance(value, str) or len(value) > 256:
        raise ValueError("invalid vocabulary package manifest field: path")
    _require(all(_matches(_PART, part) for part in value.split("/")), "path")
    return value


def _digest(value: object) -> str:
    if not isinstance(value, str) or not _matches(_DIGEST, value):
        raise ValueError("invalid vocabulary package manifest field: sha256")
    return value


def _parse_date(value: object, field_name: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"invalid vocabulary package manifest field: {field_name}")
    try:
        return parse_iso_date(value)
    except ValueError:
        raise ValueError(
            f"invalid vocabulary package manifest field: {field_name}"
        ) from None


def register_schema_contracts(registry: SchemaContractRegistry) -> None:
    """Register the packaged manifest schema without reading vocabulary content."""
    registry.register(
        SchemaContract(
            name="vocabulary_package",
            schema_id=f"https://openmed.life/schemas/{_SCHEMA}",
            owner="terminology",
            stability="experimental",
            declared_version=_VERSION,
            kind="file",
            source=f"openmed/core/schemas/json/{_SCHEMA}",
        )
    )


@dataclass(frozen=True)
class VocabularyPackageManifest:
    """Describe local package metadata without loading, building or verifying files."""

    system_key: str
    system_uri: str
    release_version: str
    effective_date: str
    expiry_date: str | None
    license_class: str
    required_notice_files: tuple[str, ...]
    source_artifact_digests: Mapping[str, str]
    content_files: Mapping[str, Mapping[str, str]]
    builder_version: str
    redistributable: bool
    schema_version: str = _VERSION
    languages: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _require(self.schema_version == _VERSION, "schema_version")
        if self.languages is not None:
            _require(isinstance(self.languages, (tuple, list)), "languages")
            try:
                languages = tuple(sorted(normalize_locale_tags(self.languages)))
            except (TypeError, ValueError):
                raise ValueError(
                    "invalid vocabulary package manifest field: languages"
                ) from None
            object.__setattr__(self, "languages", languages)
        _require(_matches(_KEY, self.system_key), "system_key")
        _require(
            isinstance(self.system_uri, str)
            and 1 <= len(self.system_uri) <= 256
            and re.fullmatch(
                r"(?:https?://[A-Za-z0-9][A-Za-z0-9./:_-]*|urn:[A-Za-z0-9][A-Za-z0-9:._-]*)",
                self.system_uri,
            )
            is not None,
            "system_uri",
        )
        known_uri = vocab.system_uri(self.system_key)
        _require(not known_uri or self.system_uri == known_uri, "system_uri")
        _require(_matches(_TOKEN, self.release_version), "release_version")
        _require(_matches(_TOKEN, self.builder_version), "builder_version")
        effective = _parse_date(self.effective_date, "effective_date")
        if self.expiry_date is not None:
            _require(
                _parse_date(self.expiry_date, "expiry_date") > effective, "expiry_date"
            )
        _require(self.license_class in _LICENSE_CLASSES, "license_class")
        _require(type(self.redistributable) is bool, "redistributable")
        _require(
            not (self.license_class == "user_licensed" and self.redistributable),
            "redistributable",
        )
        _require(
            isinstance(self.required_notice_files, (tuple, list)),
            "required_notice_files",
        )
        _require(len(self.required_notice_files) <= 64, "required_notice_files")
        notices = tuple(_path(path) for path in self.required_notice_files)
        _require(len(set(notices)) == len(notices), "required_notice_files")
        is_loinc = vocab.canonical_system(self.system_key) == "loinc" or (
            urlsplit(self.system_uri).hostname or ""
        ).lower() in {"loinc.org", "www.loinc.org"}
        _require(not is_loinc or bool(notices), "required_notice_files")

        _require(
            isinstance(self.source_artifact_digests, Mapping)
            and 1 <= len(self.source_artifact_digests) <= 64,
            "source_artifact_digests",
        )
        sources = {
            _path(path): _digest(digest)
            for path, digest in self.source_artifact_digests.items()
        }
        _require(
            isinstance(self.content_files, Mapping)
            and "concepts" in self.content_files
            and self.content_files.keys() <= _ROLES,
            "content_files",
        )
        content: dict[str, Mapping[str, str]] = {}
        for role, entry in self.content_files.items():
            _require(
                isinstance(entry, Mapping) and set(entry) == {"path", "sha256"},
                "content_files",
            )
            content[role] = MappingProxyType(
                {"path": _path(entry["path"]), "sha256": _digest(entry["sha256"])}
            )
        paths = [*notices, *(entry["path"] for entry in content.values())]
        _require(len(set(paths)) == len(paths), "content_files")
        object.__setattr__(self, "required_notice_files", notices)
        object.__setattr__(self, "source_artifact_digests", MappingProxyType(sources))
        object.__setattr__(self, "content_files", MappingProxyType(content))

    def to_dict(self) -> dict[str, Any]:
        """Return detached JSON metadata; no concept rows or display text."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "system_key": self.system_key,
            "system_uri": self.system_uri,
            "release_version": self.release_version,
            "effective_date": self.effective_date,
            "expiry_date": self.expiry_date,
            "license_class": self.license_class,
            "required_notice_files": list(self.required_notice_files),
            "source_artifact_digests": dict(self.source_artifact_digests),
            "content_files": {
                role: dict(entry) for role, entry in self.content_files.items()
            },
            "builder_version": self.builder_version,
            "redistributable": self.redistributable,
        }
        if self.languages is not None:
            payload["languages"] = list(self.languages)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VocabularyPackageManifest:
        """Read the versioned metadata without opening package contents."""
        required = {f.name for f in fields(cls)} - {"languages"}
        _require(
            isinstance(payload, Mapping)
            and set(payload) in (required, required | {"languages"}),
            "manifest",
        )
        if "languages" in payload:
            _require(payload["languages"] is not None, "languages")
        return cls(**payload)

    def to_vocabulary_snapshot(self, *, artifact_format: str) -> vocab.SnapshotManifest:
        """Project the concepts artifact to the legacy free-vocabulary loader."""
        _require(self.license_class != "user_licensed", "license_class")
        _require(_matches(_TOKEN, artifact_format), "artifact_format")
        concepts = self.content_files["concepts"]
        return vocab.SnapshotManifest(
            system=self.system_key,
            version=self.release_version,
            artifact=concepts["path"],
            sha256=concepts["sha256"],
            system_uri=self.system_uri,
            format=artifact_format,
            license_note=self.license_class,
        )

    def to_cache_snapshot(
        self, index: vocab.VocabularyIndex, *, artifact_sha256: str
    ) -> snapshot_cache.SnapshotManifest:
        """Project a caller-built alias index; its artifact hash is not a package hash."""
        snapshot = snapshot_cache.TerminologySnapshot(
            index=index,
            system_uri=self.system_uri,
            release_version=self.release_version,
            content_hash=index.content_hash,
        )
        _require(index.system == vocab.canonical_system(self.system_key), "system_key")
        return snapshot_cache.SnapshotManifest(
            system_uri=snapshot.system_uri,
            release_version=snapshot.release_version,
            content_hash=snapshot.content_hash,
            artifact_sha256=_digest(artifact_sha256),
            index_system=index.system,
            concept_count=index.concept_count,
            snapshot_key=snapshot.snapshot_key,
        )

    def to_freshness_snapshot(
        self, *, imported_at: str | datetime
    ) -> provenance.SnapshotManifest:
        """Project concepts provenance; a declared expiry is exclusive at midnight UTC."""
        expires_at = (
            None if self.expiry_date is None else self.expiry_date + "T00:00:00Z"
        )
        return provenance.SnapshotManifest(
            source_name=self.system_uri,
            source_version=self.release_version,
            checksum=self.content_files["concepts"]["sha256"],
            imported_at=imported_at,
            expiry_policy=provenance.ExpiryPolicy(
                expires_at=expires_at, reject_expired=expires_at is not None
            ),
        )
