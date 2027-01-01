"""Versioned, reference-only benchmark pack manifests.

Loading a manifest never loads a dataset, imports its declared loader, opens
a holdout, or contacts a network service. The scorer and submission workflows
are separate from this contract.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openmed.core.errors import InputError
from openmed.eval.datasets.licenses import license_for

SCHEMA_VERSION = "1.0.0"
DEFAULT_RANKING_ORDER = ("leakage:asc", "recall:desc")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}")
_NUMERIC = r"(?:0|[1-9][0-9]*)"
_PRERELEASE = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER = re.compile(
    rf"{_NUMERIC}\.{_NUMERIC}\.{_NUMERIC}"
    rf"(?:-{_PRERELEASE}(?:\.{_PRERELEASE})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64}|sha256:[0-9a-f]{64})")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_RANK = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}:(?:asc|desc)")
_SOURCE_KEYS = frozenset(
    {"dataset", "suite", "loader", "revision", "license", "access"}
)
_PACK_KEYS = frozenset(
    {
        "schema_version",
        "pack_id",
        "version",
        "task",
        "data_sources",
        "splits",
        "label_space",
        "scorer_version",
    }
)


class BenchmarkPackError(InputError):
    """A malformed manifest, with a controlled field path and reason."""

    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        self.reason = reason
        super().__init__(
            f"{field}: {reason}", details={"field": field, "reason": reason}
        )


def _object(
    value: Any,
    required: frozenset[str],
    field: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BenchmarkPackError(field, "expected_object")
    keys = set(value)
    if keys - required - optional:
        # A supplied key is untrusted; report its containing field only.
        raise BenchmarkPackError(field, "unknown_field")
    missing = required - keys
    if missing:
        raise BenchmarkPackError(f"{field}.{min(missing)}", "required")
    return value


def _match(value: Any, pattern: re.Pattern[str], field: str, reason: str) -> None:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise BenchmarkPackError(field, reason)


def _token(value: Any, field: str) -> None:
    _match(value, _TOKEN, field, "invalid_identifier")


def _tuple(value: Any, field: str) -> tuple[Any, ...]:
    if not isinstance(value, (tuple, list)) or not value:
        raise BenchmarkPackError(field, "expected_nonempty_array")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class BenchmarkSource:
    """Metadata reference to an immutable dataset revision.

    The loader and suite are identifiers, not executable imports or paths
    opened by this module. No source may contain corpus rows.
    """

    dataset: str
    suite: str
    loader: str
    revision: str
    license: str
    access: str

    def __post_init__(self) -> None:
        for name in ("dataset", "suite", "loader", "license"):
            _token(getattr(self, name), f"data_sources.{name}")
        _match(
            self.revision,
            _REVISION,
            "data_sources.revision",
            "immutable_revision_required",
        )
        if self.access not in ("public", "user-supplied"):
            raise BenchmarkPackError("data_sources.access", "invalid_access")
        # Known catalog entries cannot be relabelled as a permissive license.
        try:
            known = license_for(self.dataset)
        except ValueError:
            known = None
        if known is not None and self.license != known.license_id:
            raise BenchmarkPackError("data_sources.license", "catalog_license_mismatch")
        restrictions = " ".join(
            (self.license, known.redistribution if known is not None else "")
        ).casefold()
        dataset = self.dataset.casefold().replace("_", "-").split("/")[-1]
        credentialed = (
            dataset == "mimic"
            or dataset.startswith(("mimic-", "i2b2", "n2c2"))
            or re.search(r"(?<![a-z0-9])dua(?![a-z0-9])", restrictions) is not None
            or any(
                marker in restrictions
                for marker in (
                    "credentialed",
                    "user-supplied",
                    "never redistributed",
                )
            )
        )
        if credentialed and self.access != "user-supplied":
            raise BenchmarkPackError("data_sources.access", "user_supplied_required")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BenchmarkSource:
        """Parse a closed source object, rejecting extra keys."""
        obj = _object(value, _SOURCE_KEYS, "data_sources")
        return cls(**{key: obj[key] for key in _SOURCE_KEYS})

    def to_dict(self) -> dict[str, str]:
        """Return the metadata-only source as a JSON object."""
        return {key: getattr(self, key) for key in sorted(_SOURCE_KEYS)}


@dataclass(frozen=True, slots=True)
class BenchmarkSplits:
    """Named public development and sealed test split references."""

    public_dev: str
    sealed_test: str

    def __post_init__(self) -> None:
        _token(self.public_dev, "splits.public_dev")
        _token(self.sealed_test, "splits.sealed_test")
        if self.public_dev == self.sealed_test:
            raise BenchmarkPackError("splits.sealed_test", "split_must_differ")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BenchmarkSplits:
        """Parse the two split references without reading their data."""
        obj = _object(value, frozenset({"public_dev", "sealed_test"}), "splits")
        return cls(public_dev=obj["public_dev"], sealed_test=obj["sealed_test"])

    def to_dict(self) -> dict[str, str]:
        """Return the public split declarations, not examples or labels."""
        return {"public_dev": self.public_dev, "sealed_test": self.sealed_test}


@dataclass(frozen=True, slots=True)
class BenchmarkPack:
    """Immutable manifest for one version of a benchmark."""

    pack_id: str
    version: str
    task: str
    data_sources: tuple[BenchmarkSource, ...]
    splits: BenchmarkSplits
    label_space: tuple[str, ...]
    scorer_version: str
    ranking_order: tuple[str, ...] = DEFAULT_RANKING_ORDER
    holdout_commitment_digest: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise BenchmarkPackError("schema_version", "unsupported_version")
        for field in ("pack_id", "task"):
            _token(getattr(self, field), field)
        _match(self.version, _SEMVER, "version", "invalid_semver")
        _match(self.scorer_version, _SEMVER, "scorer_version", "invalid_semver")
        sources = _tuple(self.data_sources, "data_sources")
        if not all(isinstance(item, BenchmarkSource) for item in sources):
            raise BenchmarkPackError("data_sources", "invalid_source")
        if len(set(sources)) != len(sources):
            raise BenchmarkPackError("data_sources", "duplicate_source")
        if not isinstance(self.splits, BenchmarkSplits):
            raise BenchmarkPackError("splits", "invalid_splits")
        labels = _tuple(self.label_space, "label_space")
        for label in labels:
            _token(label, "label_space")
        if len(set(labels)) != len(labels):
            raise BenchmarkPackError("label_space", "duplicate_label")
        ranking = _tuple(self.ranking_order, "ranking_order")
        for key in ranking:
            _match(key, _RANK, "ranking_order", "invalid_rank_key")
        if len({key.rsplit(":", 1)[0] for key in ranking}) != len(ranking):
            raise BenchmarkPackError("ranking_order", "duplicate_metric")
        if self.holdout_commitment_digest is not None:
            _match(
                self.holdout_commitment_digest,
                _DIGEST,
                "holdout_commitment_digest",
                "invalid_digest",
            )
        object.__setattr__(self, "data_sources", sources)
        object.__setattr__(self, "label_space", labels)
        object.__setattr__(self, "ranking_order", ranking)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BenchmarkPack:
        """Parse and validate a metadata-only, versioned pack object."""
        obj = _object(
            value,
            _PACK_KEYS,
            "pack",
            optional=frozenset({"ranking_order", "holdout_commitment_digest"}),
        )
        digest = obj.get("holdout_commitment_digest")
        if "holdout_commitment_digest" in obj:
            _match(digest, _DIGEST, "holdout_commitment_digest", "invalid_digest")
        return cls(
            schema_version=obj["schema_version"],
            pack_id=obj["pack_id"],
            version=obj["version"],
            task=obj["task"],
            data_sources=tuple(
                BenchmarkSource.from_dict(item)
                for item in _tuple(obj["data_sources"], "data_sources")
            ),
            splits=BenchmarkSplits.from_dict(obj["splits"]),
            label_space=_tuple(obj["label_space"], "label_space"),
            scorer_version=obj["scorer_version"],
            ranking_order=_tuple(
                obj.get("ranking_order", DEFAULT_RANKING_ORDER), "ranking_order"
            ),
            holdout_commitment_digest=digest,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON-compatible public manifest."""
        value: dict[str, Any] = {
            "schema_version": self.schema_version,
            "pack_id": self.pack_id,
            "version": self.version,
            "task": self.task,
            "data_sources": [item.to_dict() for item in self.data_sources],
            "splits": self.splits.to_dict(),
            "label_space": list(self.label_space),
            "scorer_version": self.scorer_version,
            "ranking_order": list(self.ranking_order),
        }
        if self.holdout_commitment_digest is not None:
            value["holdout_commitment_digest"] = self.holdout_commitment_digest
        return value

    def to_json(self) -> str:
        """Serialize deterministic compact JSON, with no data rows."""
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise BenchmarkPackError("pack", "duplicate_key")
        value[key] = item
    return value


def load_pack(path: str | Path) -> BenchmarkPack:
    """Load a local JSON pack manifest without reading any referenced dataset.

    Raises:
        BenchmarkPackError: If reading or validating the manifest fails.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
        obj = json.loads(text, object_pairs_hook=_unique_object)
    except BenchmarkPackError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
        # Never retain the path, source JSON, or parser exception.
        pass
    else:
        return BenchmarkPack.from_dict(obj)
    raise BenchmarkPackError("pack", "unreadable_manifest")


__all__ = [
    "BenchmarkPack",
    "BenchmarkPackError",
    "BenchmarkSource",
    "BenchmarkSplits",
    "DEFAULT_RANKING_ORDER",
    "SCHEMA_VERSION",
    "load_pack",
]
