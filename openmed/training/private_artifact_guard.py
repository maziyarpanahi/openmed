"""Value-free audit of private-training artifacts for forbidden client data.

Records that pass their own validators can still be assembled into round
reports, evidence bundles and sidecar files that pick up client or site
identifiers, exact local counts and metrics, examples, tensors, gradients,
paths, endpoints, credentials or free text. This module walks such artifacts
against an allowlisted catalog of closed Draft 2020-12 schemas, built from
:mod:`openmed.training.private_training_schemas`, and names everything it finds
with a categorical code.

Findings carry only a stable code, a redacted JSON pointer, a JSONL record
ordinal or a text offset. Reports add the SHA-256 digest of the artifact and of
the rule catalog. A scanned value is never copied into a finding, a report, a
log message or an exception, and pointer segments that are not catalog field
names are replaced with ``*<ordinal>`` so a key that is itself an identifier is
not echoed either.

The guard fails closed. Unreadable, oversized, binary, non-UTF-8, malformed,
duplicate-key, non-finite, too deeply nested and uncataloged artifacts produce
a failing report rather than passing silently. It is deterministic and offline:
schema references resolve only inside the catalog and nothing is fetched.
Importing the module loads no training framework and no schema validator; the
validator is imported on first use. Its error type is rooted under
:class:`openmed.core.errors.OpenMedError`.

Example:
    >>> from openmed.training.private_artifact_guard import audit_private_artifact
    >>> report = audit_private_artifact(
    ...     {"schema_version": "openmed.training.federated_round.v1",
    ...      "state": "planned", "site_id": "placeholder-site-id"}
    ... )
    >>> report.passed, report.codes
    (False, ('forbidden_site_id',))
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.core.secrets import detect_secrets
from openmed.training.federated_schema_fingerprint import (
    fingerprint_update_schema,
)
from openmed.training.federated_update_metadata import FederatedUpdateMetadata
from openmed.training.private_training_schemas import (
    _DIGEST_PATTERN,
    EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_DIALECT,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION: Final = (
    "openmed.training.private_artifact_guard.v1"
)
FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION: Final = (
    "openmed.training.federated_update_compatibility.v1"
)
PRIVATE_EVIDENCE_BUNDLE_SCHEMA_VERSION: Final = (
    "openmed.training.private_evidence_bundle.v1"
)
MAX_EVIDENCE_BUNDLE_MEMBERS: Final = 256
ARTIFACT_FORMATS: Final = ("json", "jsonl", "text")

FINDING_CATEGORY_ARTIFACT: Final = "artifact"
FINDING_CATEGORY_FORBIDDEN_DATA: Final = "forbidden_data"
FINDING_CATEGORY_STRUCTURE: Final = "structure"

# Field names that private-training artifacts must never carry, by the code
# reported for them. The first ten codes and their canonical field names match
# tests/fixtures/private_learning_forbidden.py, which every private-learning
# validator is tested against. A name is classified only when the schema at
# that location does not allow it, so the vocabulary never overrides the
# catalog allowlist.
_FORBIDDEN_KEY_TABLE: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "forbidden_site_id": (
            "facility",
            "facility_id",
            "hospital",
            "hospital_id",
            "institution",
            "institution_id",
            "org_id",
            "organization",
            "organization_id",
            "site",
            "site_id",
            "site_ids",
            "site_name",
            "sites",
            "tenant_id",
        ),
        "forbidden_client_id": (
            "client",
            "client_id",
            "client_ids",
            "client_name",
            "clients",
            "device_id",
            "node_id",
            "participant",
            "participant_id",
            "participant_ids",
            "party_id",
            "user",
            "user_id",
            "username",
            "worker_id",
        ),
        "forbidden_path": (
            "checkpoint_path",
            "dir",
            "directory",
            "file",
            "file_name",
            "file_path",
            "filename",
            "filepath",
            "files",
            "folder",
            "local_path",
            "path",
            "paths",
            "root",
        ),
        "forbidden_endpoint": (
            "address",
            "callback",
            "endpoint",
            "endpoints",
            "host",
            "hostname",
            "ip",
            "ip_address",
            "server",
            "uri",
            "url",
            "urls",
            "webhook",
        ),
        "forbidden_example": (
            "batch",
            "batches",
            "data",
            "dataset",
            "example",
            "examples",
            "instances",
            "record",
            "records",
            "row",
            "rows",
            "sample",
            "samples",
        ),
        "forbidden_tensor": (
            "activations",
            "delta",
            "deltas",
            "embedding",
            "embeddings",
            "hidden_states",
            "logits",
            "state_dict",
            "tensor",
            "tensors",
            "weight",
            "weights",
        ),
        "forbidden_gradient": ("grad", "gradient", "gradients", "grads"),
        "forbidden_message": (
            "comment",
            "comments",
            "description",
            "detail",
            "details",
            "error",
            "error_message",
            "errors",
            "exception",
            "log",
            "logs",
            "message",
            "messages",
            "note",
            "notes",
            "reason",
            "stack_trace",
            "traceback",
        ),
        "forbidden_local_metric": (
            "accuracy",
            "auc",
            "client_metrics",
            "f1",
            "local_metric",
            "local_metrics",
            "loss",
            "losses",
            "metrics",
            "precision",
            "recall",
            "site_metrics",
        ),
        "forbidden_patient_count": (
            "cohort_size",
            "dataset_size",
            "example_count",
            "n_examples",
            "n_patients",
            "n_samples",
            "num_examples",
            "num_patients",
            "num_records",
            "num_samples",
            "patient_count",
            "patient_counts",
            "patients",
            "record_count",
            "sample_count",
        ),
        "forbidden_credential": (
            "access_token",
            "api_key",
            "apikey",
            "auth",
            "auth_token",
            "authorization",
            "bearer",
            "client_secret",
            "cookie",
            "credential",
            "credentials",
            "hf_token",
            "passphrase",
            "passwd",
            "password",
            "private_key",
            "secret",
            "secrets",
            "session",
            "session_id",
            "signing_key",
            "token",
        ),
        "forbidden_example_id": (
            "doc_id",
            "document_id",
            "document_ids",
            "encounter_id",
            "example_id",
            "example_ids",
            "mrn",
            "note_id",
            "patient_id",
            "patient_ids",
            "record_id",
            "record_ids",
            "row_id",
            "sample_id",
            "sample_ids",
            "subject_id",
        ),
        "forbidden_per_record_value": (
            "labels",
            "per_example",
            "per_record",
            "per_record_values",
            "per_sample",
            "predictions",
            "probabilities",
            "record_scores",
            "scores",
            "targets",
        ),
        "forbidden_raw_text": (
            "body",
            "completion",
            "completions",
            "content",
            "contents",
            "document",
            "documents",
            "input_text",
            "prompt",
            "prompts",
            "raw_text",
            "sentence",
            "sentences",
            "snippet",
            "snippets",
            "source_text",
            "span",
            "spans",
            "text",
            "texts",
            "transcript",
            "utterance",
        ),
        "forbidden_tokens": (
            "attention_mask",
            "input_ids",
            "token_ids",
            "tokenized",
            "tokens",
        ),
    }
)

_STRUCTURE_CODES: Final = (
    "missing_required_field",
    "oversized_collection",
    "oversized_value",
    "schema_version_drift",
    "schema_violation",
    "unexpected_value_type",
    "unknown_field",
    "unknown_nested_payload",
    "value_not_allowed",
    "value_out_of_bounds",
)
_ARTIFACT_CODES: Final = (
    "artifact_not_utf8",
    "artifact_oversized",
    "artifact_too_deep",
    "artifact_unreadable",
    "binary_artifact_unsupported",
    "duplicate_key",
    "empty_artifact",
    "malformed_json",
    "non_finite_number",
    "non_json_value",
    "too_many_records",
    "unknown_artifact_kind",
    "unsupported_artifact_format",
)

PRIVATE_ARTIFACT_FINDING_CODES: Final[Mapping[str, str]] = MappingProxyType(
    {
        **{code: FINDING_CATEGORY_FORBIDDEN_DATA for code in _FORBIDDEN_KEY_TABLE},
        **{code: FINDING_CATEGORY_STRUCTURE for code in _STRUCTURE_CODES},
        **{code: FINDING_CATEGORY_ARTIFACT for code in _ARTIFACT_CODES},
    }
)
"""Every finding code the guard can report, mapped to its category."""


def _invert_key_table() -> Mapping[str, str]:
    names: dict[str, str] = {}
    for code, entries in _FORBIDDEN_KEY_TABLE.items():
        for name in entries:
            if name in names:
                raise RuntimeError("forbidden key vocabulary is ambiguous")
            names[name] = code
    return MappingProxyType(names)


_FORBIDDEN_KEY_NAMES: Final = _invert_key_table()

_SAFE_SEGMENT = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_POINTER = re.compile(r"(?:/(?:[a-z][a-z0-9_]{0,63}|0|[1-9][0-9]*|\*[0-9]*))*\Z")
_KIND = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_SCHEMA_VERSION = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*\.v[1-9][0-9]*\Z")
_VERSION_FAMILY = re.compile(r"(.+)\.v[0-9]+\Z")

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

_URL_SPAN = re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]{1,31}://[^\s\"'<>]+")
_WWW_SPAN = re.compile(
    r"(?i)(?<![a-z0-9.-])www\.[a-z0-9-]+(?:\.[a-z0-9-]+)+[^\s\"'<>]*"
)
_IPV4_SPAN = re.compile(
    r"(?<![0-9.])(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])(?::[0-9]{1,5})?(?![0-9.])"
)
_EMAIL_SPAN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@"
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
_USERINFO_SPAN = re.compile(r"(?i)[a-z][a-z0-9+.-]{1,31}://[^/\s:@]+:[^/\s@]+@")
_POSIX_PATH_SPAN = re.compile(
    r"(?<![A-Za-z0-9_.~/:-])(?:~|\.{1,2})?/(?:[A-Za-z0-9_.@%+-]+/)+"
    r"[A-Za-z0-9_.@%+-]*"
)
_WINDOWS_PATH_SPAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:\\[^\s\"'<>|]*|\\\\[^\s\\\"'<>|]+\\[^\s\"'<>|]*"
)
_RELATIVE_PATH = re.compile(r"[A-Za-z0-9_.@%+-]+(?:[\\/][A-Za-z0-9_.@%+-]+)+[\\/]?")
_PATH_PREFIXES: Final = ("/", "~/", "./", "../")

# Text artifacts are free prose, so only identifier-shaped assignments such as
# ``client_id=...`` are classified there; prose words like "message" are not.
_TEXT_ASSIGNMENT_NAMES: Final = tuple(
    sorted(
        (
            name
            for name, code in _FORBIDDEN_KEY_NAMES.items()
            if code not in {"forbidden_message", "forbidden_raw_text"}
            and ("_" in name or name in {"apikey", "mrn", "passwd", "password"})
        ),
        key=lambda name: (-len(name), name),
    )
)
_TEXT_ASSIGNMENT = re.compile(
    r"(?i)(?<![a-z0-9_])("
    + "|".join(re.escape(name) for name in _TEXT_ASSIGNMENT_NAMES)
    + r")[\"']?\s*[:=]"
)

_SIZE_KEYWORDS: Final = MappingProxyType(
    {
        "maxItems": "oversized_collection",
        "maxProperties": "oversized_collection",
        "maxLength": "oversized_value",
    }
)
_BOUND_KEYWORDS: Final = frozenset(
    {
        "exclusiveMaximum",
        "exclusiveMinimum",
        "maxContains",
        "maximum",
        "minContains",
        "minItems",
        "minLength",
        "minProperties",
        "minimum",
        "multipleOf",
        "uniqueItems",
    }
)
_VALUE_KEYWORDS: Final = frozenset({"const", "enum", "format", "pattern"})
_SHAPE_KEYWORDS: Final = frozenset({"anyOf", "not", "oneOf", "type"})
_SNIFF_BYTES: Final = 8192


class PrivateArtifactGuardError(ValueError, LegacyRootedError):
    """Raised for guard misuse or a failed audit, without echoing input values.

    Attributes:
        report: The failing audit report when raised by
            :func:`require_clean_private_artifact`, otherwise ``None``.
    """

    def __init__(
        self, message: str, *, report: PrivateArtifactAuditReport | None = None
    ) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True, slots=True)
class PrivateArtifactGuardLimits:
    """Bounds that make an audit fail closed instead of doing unbounded work.

    Args:
        max_bytes: Largest artifact read or parsed, in bytes.
        max_depth: Deepest container nesting walked; deeper input fails.
        max_items: Largest object or array accepted anywhere in an artifact.
        max_string_length: Longest string or key accepted anywhere.
        max_records: Most JSONL records audited before the artifact fails.
        max_findings: Most findings kept in a report; the rest are counted
            only through ``truncated``.
    """

    max_bytes: int = 8 * 1024 * 1024
    max_depth: int = 32
    max_items: int = 4096
    max_string_length: int = 4096
    max_records: int = 10_000
    max_findings: int = 256

    def __post_init__(self) -> None:
        for name in (
            "max_bytes",
            "max_depth",
            "max_items",
            "max_string_length",
            "max_records",
            "max_findings",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise PrivateArtifactGuardError("invalid private artifact guard limits")


@dataclass(frozen=True, slots=True)
class PrivateArtifactFinding:
    """One value-free finding.

    Attributes:
        code: Stable code from :data:`PRIVATE_ARTIFACT_FINDING_CODES`.
        pointer: RFC 6901 pointer into the JSON record. Segments that are not
            catalog or forbidden-vocabulary field names are ``*<ordinal>``,
            the key's zero-based position in its object. Empty for the root,
            for artifact-level findings and for text findings.
        record: Zero-based JSONL line index, or ``None``.
        offset: Half-open character offsets into a text artifact, or ``None``.
    """

    code: str
    pointer: str = ""
    record: int | None = None
    offset: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in (
            PRIVATE_ARTIFACT_FINDING_CODES
        ):
            raise PrivateArtifactGuardError("unknown private artifact finding code")
        if type(self.pointer) is not str or _POINTER.fullmatch(self.pointer) is None:
            raise PrivateArtifactGuardError("invalid private artifact pointer")
        if self.record is not None and (
            type(self.record) is not int or self.record < 0
        ):
            raise PrivateArtifactGuardError("invalid private artifact record")
        if self.offset is not None:
            if (
                type(self.offset) is not tuple
                or len(self.offset) != 2
                or any(type(item) is not int for item in self.offset)
                or not 0 <= self.offset[0] < self.offset[1]
            ):
                raise PrivateArtifactGuardError("invalid private artifact offset")

    @property
    def category(self) -> str:
        """Return ``forbidden_data``, ``structure`` or ``artifact``."""
        return PRIVATE_ARTIFACT_FINDING_CODES[self.code]

    @property
    def sort_key(self) -> tuple[int, str, tuple[int, int], str]:
        """Return the deterministic ordering key used in reports."""
        return (
            -1 if self.record is None else self.record,
            self.pointer,
            (-1, -1) if self.offset is None else self.offset,
            self.code,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the finding's value-free fields as a fresh mapping."""
        return {
            "code": self.code,
            "category": self.category,
            "pointer": self.pointer,
            "record": self.record,
            "offset": None if self.offset is None else list(self.offset),
        }


@dataclass(frozen=True, slots=True)
class PrivateArtifactAuditReport:
    """The value-free result of auditing one artifact.

    Attributes:
        artifact_digest: ``sha256:`` digest of the audited bytes (canonical
            JSON for an in-memory mapping), or ``None`` when the artifact could
            not be read in full.
        artifact_format: ``json``, ``jsonl``, ``text``, or ``None`` when no
            supported format was established.
        artifact_kinds: Sorted catalog kinds the records were checked against.
        record_count: JSON records audited (one for JSON, zero for text).
        findings: Sorted findings; empty when the artifact passed.
        truncated: Whether findings beyond the limit were dropped.
        catalog_digest: Digest of the schema catalog and forbidden vocabulary
            the audit used.
        schema_version: Report schema identifier.
    """

    artifact_digest: str | None
    artifact_format: str | None
    artifact_kinds: tuple[str, ...]
    record_count: int
    findings: tuple[PrivateArtifactFinding, ...]
    truncated: bool
    catalog_digest: str
    schema_version: str = PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION

    @property
    def passed(self) -> bool:
        """Return whether the artifact produced no finding at all."""
        return not self.findings and not self.truncated

    @property
    def codes(self) -> tuple[str, ...]:
        """Return the sorted distinct finding codes."""
        return tuple(sorted({finding.code for finding in self.findings}))

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a fresh JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "artifact_digest": self.artifact_digest,
            "artifact_format": self.artifact_format,
            "artifact_kinds": list(self.artifact_kinds),
            "record_count": self.record_count,
            "passed": self.passed,
            "codes": list(self.codes),
            "findings": [finding.to_dict() for finding in self.findings],
            "truncated": self.truncated,
            "catalog_digest": self.catalog_digest,
        }

    def to_json(self) -> str:
        """Render the report as byte-stable compact JSON."""
        return _canonical_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class PrivateArtifactAuditSummary:
    """Reports for several artifacts, in input order, with no paths or names.

    Attributes:
        reports: One report per audited artifact, in input order.
    """

    reports: tuple[PrivateArtifactAuditReport, ...]

    @property
    def passed(self) -> bool:
        """Return whether at least one artifact was audited and all passed."""
        return bool(self.reports) and all(report.passed for report in self.reports)

    @property
    def codes(self) -> tuple[str, ...]:
        """Return the sorted distinct finding codes across every report."""
        return tuple(sorted({code for report in self.reports for code in report.codes}))

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a fresh JSON-compatible mapping."""
        return {
            "schema_version": PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION,
            "passed": self.passed,
            "codes": list(self.codes),
            "reports": [report.to_dict() for report in self.reports],
        }


def build_federated_update_compatibility_schema() -> dict[str, Any]:
    """Build the closed schema for an update-schema compatibility record.

    The record compares two content-free update-schema fingerprints from
    :func:`openmed.training.federated_schema_fingerprint.fingerprint_update_schema`.

    Returns:
        A fresh JSON-compatible Draft 2020-12 schema mapping.
    """

    digest = {"type": "string", "pattern": _DIGEST_PATTERN}
    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": (
            "urn:openmed:training:federated_update_compatibility:"
            f"{FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION}"
        ),
        "type": "object",
        "additionalProperties": False,
        "required": [
            "compatible",
            "expected_schema_fingerprint",
            "model_digest",
            "observed_schema_fingerprint",
            "schema_version",
        ],
        "properties": {
            "schema_version": {
                "type": "string",
                "const": FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION,
            },
            "model_digest": dict(digest),
            "expected_schema_fingerprint": dict(digest),
            "observed_schema_fingerprint": dict(digest),
            "compatible": {"type": "boolean"},
        },
    }


# Experimental private-training schemas the built-in catalog accepts as
# artifacts. Every other experimental schema describes a protocol message
# between sites and a coordinator, which carries round pseudonyms, keys,
# signatures, seeds, ciphertexts or masked values, or declares a field name the
# forbidden vocabulary classifies. Records of those kinds keep failing the
# audit as ``unknown_artifact_kind``; a new experimental schema is not accepted
# as an artifact until it is listed here.
_ARTIFACT_EXPERIMENTAL_KINDS: Final = frozenset(
    {
        "federated_aggregate_commitment",
        "federated_client_capabilities",
        "federated_contribution_declaration",
        "federated_fixed_point_codec",
        "federated_holdout_evidence",
        "federated_protocol_profile",
        "federated_round_manifest",
        "federated_round_schedule_v2",
        "federated_secure_aggregation_parameters",
    }
)


def _catalog_schema_builders() -> dict[str, Callable[[], dict[str, Any]]]:
    return {
        **PRIVATE_TRAINING_SCHEMA_BUILDERS,
        **{
            kind: EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS[kind]
            for kind in sorted(_ARTIFACT_EXPERIMENTAL_KINDS)
        },
    }


def _evidence_member_kinds() -> tuple[str, ...]:
    return (*sorted(_catalog_schema_builders()), "federated_update_compatibility")


def build_private_evidence_bundle_schema() -> dict[str, Any]:
    """Build the closed schema for a private-training evidence bundle.

    A bundle lists up to :data:`MAX_EVIDENCE_BUNDLE_MEMBERS` members. Each
    member names a catalog kind and a ``sha256:`` digest, and may embed the
    member artifact, which is then checked against that kind's schema. An
    embedded artifact under an unknown kind is rejected.

    Returns:
        A fresh JSON-compatible Draft 2020-12 schema mapping.
    """

    kinds = list(_evidence_member_kinds())
    definitions: dict[str, Any] = {
        kind: builder() for kind, builder in _catalog_schema_builders().items()
    }
    definitions["federated_update_compatibility"] = (
        build_federated_update_compatibility_schema()
    )
    branches: list[dict[str, Any]] = [
        {
            "if": {"required": ["kind"], "properties": {"kind": {"const": kind}}},
            "then": {"properties": {"artifact": {"$ref": f"#/$defs/{kind}"}}},
        }
        for kind in kinds
    ]
    branches.append(
        {
            "if": {
                "not": {
                    "required": ["kind"],
                    "properties": {"kind": {"enum": kinds}},
                }
            },
            "then": {"properties": {"artifact": {"not": {}}}},
        }
    )
    definitions["evidence_member"] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["digest", "kind"],
        "properties": {
            "kind": {"type": "string", "enum": kinds},
            "digest": {"type": "string", "pattern": _DIGEST_PATTERN},
            "artifact": {},
        },
        "allOf": branches,
    }
    return {
        "$schema": PRIVATE_TRAINING_SCHEMA_DIALECT,
        "$id": (
            "urn:openmed:training:private_training_evidence_bundle:"
            f"{PRIVATE_EVIDENCE_BUNDLE_SCHEMA_VERSION}"
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["members", "schema_version"],
        "properties": {
            "schema_version": {
                "type": "string",
                "const": PRIVATE_EVIDENCE_BUNDLE_SCHEMA_VERSION,
            },
            "members": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_EVIDENCE_BUNDLE_MEMBERS,
                "items": {"$ref": "#/$defs/evidence_member"},
            },
        },
        "$defs": definitions,
    }


def build_federated_update_compatibility(
    expected: FederatedUpdateMetadata, observed: FederatedUpdateMetadata
) -> dict[str, Any]:
    """Build a value-free compatibility record for two validated updates.

    Args:
        expected: Metadata whose schema the coordinator expects.
        observed: Metadata whose schema a participant declared.

    Returns:
        A fresh ``federated_update_compatibility`` mapping holding the
        expected model digest, both schema fingerprints and whether they match.

    Raises:
        TypeError: If either argument is not validated update metadata.
    """

    expected_fingerprint = fingerprint_update_schema(expected)
    observed_fingerprint = fingerprint_update_schema(observed)
    return {
        "schema_version": FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION,
        "model_digest": expected.model_digest,
        "expected_schema_fingerprint": expected_fingerprint,
        "observed_schema_fingerprint": observed_fingerprint,
        "compatible": expected_fingerprint == observed_fingerprint,
    }


def private_artifact_digest(artifact: Mapping[str, Any]) -> str:
    """Return the ``sha256:`` digest of a mapping's canonical JSON form.

    This is the digest an audit reports for an in-memory mapping, so evidence
    bundles can cite members by the same identity.

    Raises:
        PrivateArtifactGuardError: If the mapping is not finite, acyclic JSON.
    """

    if not isinstance(artifact, Mapping):
        raise PrivateArtifactGuardError("private artifact must be a mapping")
    try:
        data = _canonical_json(artifact).encode("ascii")
    except (RecursionError, TypeError, ValueError):
        raise PrivateArtifactGuardError("private artifact is not finite JSON") from None
    return _sha256(data)


def build_private_evidence_bundle(
    members: Iterable[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build an evidence bundle that embeds each member with its digest.

    Args:
        members: ``(kind, artifact)`` pairs in the order they should appear.

    Returns:
        A fresh ``private_training_evidence_bundle`` mapping. The bundle is
        not audited here; pass it to :func:`audit_private_artifact`.

    Raises:
        PrivateArtifactGuardError: If a kind is not an evidence member kind or
            an artifact is not finite JSON.
    """

    allowed = set(_evidence_member_kinds())
    entries = []
    for kind, artifact in members:
        if type(kind) is not str or kind not in allowed:
            raise PrivateArtifactGuardError("unknown evidence member kind")
        entries.append(
            {
                "kind": kind,
                "digest": private_artifact_digest(artifact),
                "artifact": json.loads(_canonical_json(artifact)),
            }
        )
    return {
        "schema_version": PRIVATE_EVIDENCE_BUNDLE_SCHEMA_VERSION,
        "members": entries,
    }


def _guard_schema_builders() -> dict[str, Any]:
    return {
        "federated_update_compatibility": build_federated_update_compatibility_schema,
        "private_training_evidence_bundle": build_private_evidence_bundle_schema,
    }


def classify_forbidden_key(key: str) -> str | None:
    """Classify a field name that a private-training artifact must not carry.

    Names are compared after folding case, splitting ``camelCase`` and
    treating any run of non-alphanumeric characters as ``_``. Exact names from
    the forbidden vocabulary win; otherwise ordered suffix rules catch common
    variants such as ``hospital_site_id`` or ``per_example_loss``.

    Args:
        key: A JSON object key.

    Returns:
        A ``forbidden_*`` code, or ``None`` when the name is not recognized.
        The guard reports unrecognized unknown keys as ``unknown_field`` or
        ``unknown_nested_payload``.
    """

    if type(key) is not str:
        return None
    name = _normalise_key(key)
    if not name:
        return None
    code = _FORBIDDEN_KEY_NAMES.get(name)
    if code is not None:
        return code
    return _classify_name_parts(tuple(name.split("_")))


def _normalise_key(key: str) -> str:
    spaced = _CAMEL_BOUNDARY.sub("_", key[:256])
    return _NON_ALNUM.sub("_", spaced.casefold()).strip("_")


_CREDENTIAL_TAILS: Final = frozenset(
    {
        "apikey",
        "cookie",
        "cookies",
        "credential",
        "credentials",
        "passphrase",
        "passwd",
        "password",
        "secret",
        "secrets",
        "token",
    }
)
_CREDENTIAL_PAIRS: Final = frozenset(
    {
        ("access", "key"),
        ("api", "key"),
        ("private", "key"),
        ("secret", "key"),
        ("session", "id"),
        ("signing", "key"),
    }
)
_RECORD_WORDS: Final = frozenset(
    {
        "doc",
        "document",
        "encounter",
        "example",
        "instance",
        "note",
        "patient",
        "record",
        "row",
        "sample",
        "subject",
    }
)
_PLURAL_RECORD_WORDS: Final = frozenset(
    {
        "documents",
        "encounters",
        "examples",
        "notes",
        "patients",
        "records",
        "rows",
        "samples",
    }
)
_COUNT_TAILS: Final = frozenset({"count", "counts", "n", "num", "number", "total"})
_ID_TAILS: Final = frozenset({"id", "ids", "uid", "uuid"})
_NAME_TAILS: Final = _ID_TAILS | frozenset(
    {"code", "codes", "key", "label", "name", "names"}
)
_METRIC_TAILS: Final = frozenset(
    {
        "accuracy",
        "auc",
        "f1",
        "loss",
        "losses",
        "metric",
        "metrics",
        "precision",
        "recall",
        "score",
        "scores",
        "stats",
        "statistics",
    }
)
_LOCAL_WORDS: Final = frozenset({"client", "local", "node", "participant", "site"})
_SITE_WORDS: Final = frozenset(
    {
        "clinic",
        "facility",
        "hospital",
        "institution",
        "org",
        "organization",
        "site",
        "sites",
        "tenant",
    }
)
_CLIENT_WORDS: Final = frozenset(
    {
        "client",
        "clients",
        "device",
        "node",
        "participant",
        "participants",
        "party",
        "user",
        "worker",
    }
)
_SUFFIX_CODES: Final = (
    (
        frozenset({"dir", "dirs", "directory", "file", "filename", "filepath"})
        | frozenset({"filenames", "files", "folder", "path", "paths"}),
        "forbidden_path",
    ),
    (
        frozenset({"address", "endpoint", "endpoints", "host", "hostname", "hosts"})
        | frozenset({"uri", "uris", "url", "urls", "webhook"}),
        "forbidden_endpoint",
    ),
    (
        frozenset({"activations", "embedding", "embeddings", "logits", "tensor"})
        | frozenset({"tensors", "weights"}),
        "forbidden_tensor",
    ),
    (
        frozenset({"completion", "completions", "content", "contents", "prompt"})
        | frozenset({"prompts", "sentence", "sentences", "snippet", "snippets"})
        | frozenset({"text", "texts", "transcript", "transcripts", "utterance"}),
        "forbidden_raw_text",
    ),
    (
        frozenset({"comment", "comments", "description", "message", "messages"})
        | frozenset({"note", "notes", "traceback"}),
        "forbidden_message",
    ),
    (
        frozenset({"example", "examples", "record", "records", "rows", "sample"})
        | frozenset({"samples"}),
        "forbidden_example",
    ),
)


def _classify_name_parts(parts: tuple[str, ...]) -> str | None:
    last = parts[-1]
    words = frozenset(parts)
    if last in _CREDENTIAL_TAILS or parts[-2:] in _CREDENTIAL_PAIRS:
        return "forbidden_credential"
    if last in {"tokenized", "tokens"} or parts[-2:] in {
        ("attention", "mask"),
        ("input", "ids"),
        ("token", "ids"),
    }:
        return "forbidden_tokens"
    if last in {"grad", "gradient", "gradients", "grads"}:
        return "forbidden_gradient"
    if (
        len(parts) > 1
        and parts[0] == "per"
        and (parts[1] in _RECORD_WORDS or parts[1] in _PLURAL_RECORD_WORDS)
    ):
        return "forbidden_per_record_value"
    if (
        (words & {"patient", "patients"} and last in _COUNT_TAILS | {"size"})
        or (
            len(parts) > 1
            and parts[0] in {"n", "num", "number"}
            and parts[1] in _PLURAL_RECORD_WORDS
        )
        or (len(parts) > 1 and parts[-2] in _RECORD_WORDS and last in _COUNT_TAILS)
    ):
        return "forbidden_patient_count"
    if last in _ID_TAILS | {"mrn"} and words & _RECORD_WORDS:
        return "forbidden_example_id"
    if words & _LOCAL_WORDS and last in _METRIC_TAILS:
        return "forbidden_local_metric"
    if words & _SITE_WORDS and last in _NAME_TAILS:
        return "forbidden_site_id"
    if words & _CLIENT_WORDS and last in _NAME_TAILS:
        return "forbidden_client_id"
    if parts[-2:] == ("state", "dict"):
        return "forbidden_tensor"
    for tails, code in _SUFFIX_CODES:
        if last in tails:
            return code
    return None


def audit_private_artifact(
    artifact: Mapping[str, Any] | bytes | bytearray | os.PathLike[str],
    *,
    kind: str | None = None,
    artifact_format: str | None = None,
    catalog: PrivateArtifactCatalog | None = None,
    limits: PrivateArtifactGuardLimits | None = None,
) -> PrivateArtifactAuditReport:
    """Audit one private-training artifact for forbidden client data.

    Args:
        artifact: A parsed JSON object, the raw bytes of an artifact, or a
            filesystem path. Plain strings are rejected because they are
            ambiguous; wrap paths in :class:`pathlib.Path` and encode content.
        kind: Catalog kind every JSON record must match. When omitted, each
            record's ``schema_version`` selects the kind, and a known schema
            family with another version is reported as drift.
        artifact_format: ``json``, ``jsonl`` or ``text``. When omitted it is
            taken from the file suffix or sniffed; binary or unrecognized
            content fails closed.
        catalog: Schema catalog; defaults to :meth:`PrivateArtifactCatalog.default`.
        limits: Audit bounds; defaults to :class:`PrivateArtifactGuardLimits`.

    Returns:
        A value-free report. ``report.passed`` is true only when nothing was
        found.

    Raises:
        TypeError: If ``artifact`` is not a supported input type.
        PrivateArtifactGuardError: If ``kind``, ``artifact_format``,
            ``catalog`` or ``limits`` is invalid.
    """

    catalog = PrivateArtifactCatalog.default() if catalog is None else catalog
    if not isinstance(catalog, PrivateArtifactCatalog):
        raise PrivateArtifactGuardError("invalid private artifact catalog")
    limits = PrivateArtifactGuardLimits() if limits is None else limits
    if not isinstance(limits, PrivateArtifactGuardLimits):
        raise PrivateArtifactGuardError("invalid private artifact guard limits")
    if kind is not None and (type(kind) is not str or kind not in catalog.kinds):
        raise PrivateArtifactGuardError("unknown private artifact kind")
    if artifact_format is not None and (
        type(artifact_format) is not str or artifact_format not in ARTIFACT_FORMATS
    ):
        raise PrivateArtifactGuardError("unsupported private artifact format")

    audit = _Audit(catalog, limits)
    if isinstance(artifact, Mapping):
        audit.run_mapping(artifact, kind)
    elif isinstance(artifact, (bytes, bytearray, memoryview)):
        audit.run_bytes(bytes(artifact), artifact_format, kind)
    elif isinstance(artifact, os.PathLike):
        audit.run_path(artifact, artifact_format, kind)
    else:
        raise TypeError("artifact must be a mapping, bytes, or a filesystem path")
    return audit.report()


def require_clean_private_artifact(
    artifact: Mapping[str, Any] | bytes | bytearray | os.PathLike[str],
    *,
    kind: str | None = None,
    artifact_format: str | None = None,
    catalog: PrivateArtifactCatalog | None = None,
    limits: PrivateArtifactGuardLimits | None = None,
) -> PrivateArtifactAuditReport:
    """Audit an artifact and raise unless it passed.

    Takes the same arguments as :func:`audit_private_artifact`.

    Returns:
        The passing report.

    Raises:
        PrivateArtifactGuardError: If any finding was reported. The message
            lists finding codes only and the report is attached as ``report``.
    """

    report = audit_private_artifact(
        artifact,
        kind=kind,
        artifact_format=artifact_format,
        catalog=catalog,
        limits=limits,
    )
    if not report.passed:
        raise PrivateArtifactGuardError(
            "private artifact failed the forbidden-data audit: "
            + ", ".join(report.codes),
            report=report,
        )
    return report


def audit_private_artifacts(
    artifacts: Iterable[Mapping[str, Any] | bytes | bytearray | os.PathLike[str]],
    *,
    catalog: PrivateArtifactCatalog | None = None,
    limits: PrivateArtifactGuardLimits | None = None,
) -> PrivateArtifactAuditSummary:
    """Audit several artifacts, selecting each record's kind automatically.

    The summary keeps input order and never records paths or file names, so
    a caller maps reports back to its own inputs by position. An empty input
    does not pass.
    """

    return PrivateArtifactAuditSummary(
        tuple(
            audit_private_artifact(artifact, catalog=catalog, limits=limits)
            for artifact in artifacts
        )
    )


class PrivateArtifactCatalog:
    """An allowlisted catalog of closed private-training artifact schemas.

    Every schema must be a Draft 2020-12 object schema with an exact
    ``schema_version`` constant, ``additionalProperties: false`` on every
    object it describes, no ``patternProperties`` and only fragment-local
    ``$ref`` values. Kinds and schema versions are unique. Several versions
    of one schema-version family are allowed only when every one of them has
    an ``$id`` made of the same contract id followed by its own version, as
    the v1 and v2 round schedules do; a record with another version of a
    cataloged family is checked against the family's latest version.

    Args:
        schemas: Mapping from kind to schema. The schemas are copied.

    Raises:
        PrivateArtifactGuardError: If a kind or schema breaks those rules.
    """

    __slots__ = (
        "_digest",
        "_families",
        "_safe_segments",
        "_schemas",
        "_validators",
        "_versions",
    )

    def __init__(self, schemas: Mapping[str, Mapping[str, Any]]) -> None:
        if not isinstance(schemas, Mapping) or not schemas:
            raise PrivateArtifactGuardError("private artifact catalog is empty")
        rendered: dict[str, str] = {}
        versions: dict[str, str] = {}
        families: dict[str, tuple[int, str, str | None]] = {}
        segments = {name for name in _FORBIDDEN_KEY_NAMES if _SAFE_SEGMENT.match(name)}
        for kind in schemas:
            if type(kind) is not str or _KIND.fullmatch(kind) is None:
                raise PrivateArtifactGuardError("invalid private artifact kind")
        for kind in sorted(schemas):
            try:
                text = _canonical_json(schemas[kind])
            except (RecursionError, TypeError, ValueError):
                raise PrivateArtifactGuardError(
                    "invalid private artifact schema"
                ) from None
            schema = json.loads(text)
            version, names = _check_closed_schema(schema)
            family = _VERSION_FAMILY.fullmatch(version)
            assert family is not None
            contract = _contract_id(schema, version)
            major = int(version.rsplit(".v", 1)[1])
            earlier = families.get(family.group(1))
            if version in versions or (
                earlier is not None and (contract is None or contract != earlier[2])
            ):
                raise PrivateArtifactGuardError(
                    "duplicate private artifact schema version"
                )
            versions[version] = kind
            if earlier is None or major > earlier[0]:
                families[family.group(1)] = (major, kind, contract)
            segments.update(name for name in names if _SAFE_SEGMENT.match(name))
            rendered[kind] = text
        self._schemas: Mapping[str, str] = MappingProxyType(rendered)
        self._versions: Mapping[str, str] = MappingProxyType(versions)
        self._families: Mapping[str, str] = MappingProxyType(
            {family: latest[1] for family, latest in families.items()}
        )
        self._safe_segments = frozenset(segments)
        self._validators: dict[str, Any] = {}
        self._digest = _sha256(
            _canonical_json(
                {
                    "guard": PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION,
                    "forbidden_keys": {
                        code: list(names)
                        for code, names in _FORBIDDEN_KEY_TABLE.items()
                    },
                    "schemas": {
                        kind: json.loads(text) for kind, text in rendered.items()
                    },
                }
            ).encode("ascii")
        )

    @classmethod
    def default(cls) -> PrivateArtifactCatalog:
        """Return the shared catalog of every built-in private-training schema.

        It holds the five stable :mod:`openmed.training.private_training_schemas`
        kinds, the experimental kinds that describe artifacts rather than
        protocol messages, ``federated_update_compatibility`` and
        ``private_training_evidence_bundle``.
        """

        return _default_catalog()

    @property
    def kinds(self) -> tuple[str, ...]:
        """Return the sorted catalog kinds."""
        return tuple(self._schemas)

    @property
    def digest(self) -> str:
        """Return the digest of the schemas and forbidden vocabulary."""
        return self._digest

    def schema(self, kind: str) -> dict[str, Any]:
        """Return a fresh copy of one kind's schema.

        Raises:
            PrivateArtifactGuardError: If the kind is not cataloged.
        """

        if type(kind) is not str or kind not in self._schemas:
            raise PrivateArtifactGuardError("unknown private artifact kind")
        return json.loads(self._schemas[kind])

    def schema_version(self, kind: str) -> str:
        """Return the exact ``schema_version`` constant one kind requires."""
        return self.schema(kind)["properties"]["schema_version"]["const"]

    def with_schema(
        self, kind: str, schema: Mapping[str, Any]
    ) -> PrivateArtifactCatalog:
        """Return a new catalog that also allows one more closed schema.

        Raises:
            PrivateArtifactGuardError: If the kind exists or the schema is not
                closed.
        """

        if type(kind) is str and kind in self._schemas:
            raise PrivateArtifactGuardError("private artifact kind already exists")
        merged: dict[str, Mapping[str, Any]] = {
            name: json.loads(text) for name, text in self._schemas.items()
        }
        merged[kind] = schema
        return PrivateArtifactCatalog(merged)

    def _detect_kind(self, root: Any) -> str | None:
        if not isinstance(root, dict):
            return None
        version = root.get("schema_version")
        if type(version) is not str or len(version) > 256:
            return None
        kind = self._versions.get(version)
        if kind is None:
            family = _VERSION_FAMILY.fullmatch(version)
            if family is not None:
                kind = self._families.get(family.group(1))
        return kind

    def _validator(self, kind: str) -> Any:
        validator = self._validators.get(kind)
        if validator is None:
            from jsonschema import Draft202012Validator
            from referencing import Registry

            validator = Draft202012Validator(
                json.loads(self._schemas[kind]),
                registry=Registry(retrieve=_refuse_retrieval),
                format_checker=Draft202012Validator.FORMAT_CHECKER,
            )
            self._validators[kind] = validator
        return validator


@lru_cache(maxsize=1)
def _default_catalog() -> PrivateArtifactCatalog:
    schemas: dict[str, Any] = {
        kind: builder() for kind, builder in _catalog_schema_builders().items()
    }
    for kind, builder in _guard_schema_builders().items():
        schemas[kind] = builder()
    return PrivateArtifactCatalog(schemas)


def _refuse_retrieval(uri: str) -> Any:
    raise LookupError("external schema resolution is disabled")


def _check_closed_schema(schema: Any) -> tuple[str, frozenset[str]]:
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    invalid = PrivateArtifactGuardError("invalid private artifact schema")
    if not isinstance(schema, dict):
        raise invalid
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise invalid from None
    properties = schema.get("properties")
    version_schema = (
        properties.get("schema_version") if isinstance(properties, dict) else None
    )
    version = version_schema.get("const") if isinstance(version_schema, dict) else None
    if (
        schema.get("$schema") != PRIVATE_TRAINING_SCHEMA_DIALECT
        or schema.get("type") != "object"
        or type(version) is not str
        or _SCHEMA_VERSION.fullmatch(version) is None
        or "schema_version" not in schema.get("required", ())
    ):
        raise invalid
    names: set[str] = set()
    for node, refinement in _iter_schema_nodes(schema, refinement=False):
        reference = node.get("$ref")
        if reference is not None and not (
            type(reference) is str and reference.startswith("#")
        ):
            raise invalid
        if any(
            keyword in node
            for keyword in ("$dynamicRef", "patternProperties", "unevaluatedProperties")
        ):
            raise invalid
        additional = node.get("additionalProperties", False)
        if additional is not False:
            raise invalid
        declared = node.get("type")
        objectish = (
            "properties" in node
            or declared == "object"
            or (isinstance(declared, list) and "object" in declared)
        )
        if (
            objectish
            and not refinement
            and node.get("additionalProperties") is not False
        ):
            raise invalid
        names.update(node.get("properties", {}))
        names.update(item for item in node.get("required", ()) if type(item) is str)
    return version, frozenset(names)


def _iter_schema_nodes(
    node: Any, *, refinement: bool
) -> Iterator[tuple[dict[str, Any], bool]]:
    if isinstance(node, bool):
        return
    if not isinstance(node, dict):
        raise PrivateArtifactGuardError("invalid private artifact schema")
    yield node, refinement
    for keyword in ("properties", "$defs", "dependentSchemas"):
        children = node.get(keyword, {})
        if isinstance(children, dict):
            for child in children.values():
                yield from _iter_schema_nodes(child, refinement=False)
    for keyword in ("items", "contains", "propertyNames", "unevaluatedItems"):
        if keyword in node:
            yield from _iter_schema_nodes(node[keyword], refinement=False)
    for child in node.get("prefixItems", ()):
        yield from _iter_schema_nodes(child, refinement=False)
    # A condition only selects and a negation only forbids, so neither can
    # admit a field and both may list properties without closing.
    for keyword in ("if", "not"):
        if keyword in node:
            yield from _iter_schema_nodes(node[keyword], refinement=True)
    # Branches and conjuncts narrow the instance of the node that holds them.
    # Under a closed object, or under such a narrowing, that instance cannot
    # gain a field, so they may list properties without closing; anywhere else
    # each branch describes the instance on its own and must be closed.
    narrowing = refinement or _closes_object(node)
    for keyword in ("then", "else"):
        if keyword in node:
            yield from _iter_schema_nodes(node[keyword], refinement=narrowing)
    for keyword in ("allOf", "anyOf", "oneOf"):
        for child in node.get(keyword, ()):
            yield from _iter_schema_nodes(child, refinement=narrowing)


def _closes_object(node: dict[str, Any]) -> bool:
    declared = node.get("type")
    return node.get("additionalProperties") is False and (
        "properties" in node
        or declared == "object"
        or (isinstance(declared, list) and "object" in declared)
    )


def _contract_id(schema: Mapping[str, Any], version: str) -> str | None:
    # The ``$id`` without its trailing version names the contract a version
    # belongs to; schemas without one cannot share a version family.
    identifier = schema.get("$id")
    if type(identifier) is not str or not identifier.endswith(version):
        return None
    contract = identifier[: -len(version)]
    return contract or None


class _ParseFailure(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _ParseFailure("duplicate_key")
        result[key] = value
    return result


def _reject_constant(_name: str) -> Any:
    raise _ParseFailure("non_finite_number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _ParseFailure("non_finite_number")
    return value


def _parse_json(text: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_object_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except _ParseFailure:
        raise
    except RecursionError:
        raise _ParseFailure("artifact_too_deep") from None
    except (TypeError, ValueError):
        raise _ParseFailure("malformed_json") from None


class _Audit:
    """Collects findings for one artifact; never stores scanned values."""

    def __init__(
        self, catalog: PrivateArtifactCatalog, limits: PrivateArtifactGuardLimits
    ) -> None:
        self.catalog = catalog
        self.limits = limits
        self.findings: dict[tuple[Any, ...], PrivateArtifactFinding] = {}
        self.kinds: set[str] = set()
        self.digest: str | None = None
        self.format: str | None = None
        self.records = 0

    def add(
        self,
        code: str,
        *,
        root: Any = None,
        path: tuple[str | int, ...] = (),
        record: int | None = None,
        offset: tuple[int, int] | None = None,
    ) -> None:
        pointer = _render_pointer(root, path, self.catalog._safe_segments)
        finding = PrivateArtifactFinding(
            code=code, pointer=pointer, record=record, offset=offset
        )
        self.findings.setdefault(finding.sort_key, finding)

    def report(self) -> PrivateArtifactAuditReport:
        ordered = sorted(self.findings.values(), key=lambda item: item.sort_key)
        kept = tuple(ordered[: self.limits.max_findings])
        return PrivateArtifactAuditReport(
            artifact_digest=self.digest,
            artifact_format=self.format,
            artifact_kinds=tuple(sorted(self.kinds)),
            record_count=self.records,
            findings=kept,
            truncated=len(ordered) > len(kept),
            catalog_digest=self.catalog.digest,
        )

    def run_mapping(self, artifact: Mapping[str, Any], kind: str | None) -> None:
        try:
            data = _canonical_json(artifact).encode("ascii")
        except RecursionError:
            self.add("artifact_too_deep")
            return
        except (TypeError, ValueError):
            self.add("non_json_value")
            return
        self.run_bytes(data, "json", kind)

    def run_path(
        self, path: os.PathLike[str], artifact_format: str | None, kind: str | None
    ) -> None:
        try:
            location = os.fspath(path)
            info = os.stat(location)
        except (OSError, TypeError, ValueError):
            self.add("artifact_unreadable")
            return
        if not stat.S_ISREG(info.st_mode):
            self.add("artifact_unreadable")
            return
        if info.st_size > self.limits.max_bytes:
            self.add("artifact_oversized")
            return
        try:
            with open(location, "rb") as handle:
                data = handle.read(self.limits.max_bytes + 1)
        except OSError:
            self.add("artifact_unreadable")
            return
        if len(data) > self.limits.max_bytes:
            self.add("artifact_oversized")
            return
        if artifact_format is None:
            artifact_format = _format_from_suffix(location)
        self.run_bytes(data, artifact_format, kind)

    def run_bytes(
        self, data: bytes, artifact_format: str | None, kind: str | None
    ) -> None:
        self.digest = _sha256(data)
        if len(data) > self.limits.max_bytes:
            self.add("artifact_oversized")
            return
        sniffing = artifact_format is None
        if b"\x00" in (data[:_SNIFF_BYTES] if sniffing else data):
            self.add("binary_artifact_unsupported")
            return
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            self.add("binary_artifact_unsupported" if sniffing else "artifact_not_utf8")
            return
        if sniffing:
            artifact_format = _sniff_format(text)
            if artifact_format is None:
                self.add("unsupported_artifact_format")
                return
        self.format = artifact_format
        if artifact_format == "text":
            self.run_text(text)
        elif artifact_format == "jsonl":
            self.run_jsonl(text, kind)
        else:
            self.records = 1
            self.run_json_text(text, kind, None)

    def run_jsonl(self, text: str, kind: str | None) -> None:
        for index, line in enumerate(text.split("\n")):
            if not line.strip():
                continue
            if self.records >= self.limits.max_records:
                self.add("too_many_records")
                return
            self.records += 1
            self.run_json_text(line, kind, index)
        if self.records == 0:
            self.add("empty_artifact")

    def run_json_text(self, text: str, kind: str | None, record: int | None) -> None:
        try:
            root = _parse_json(text)
        except _ParseFailure as failure:
            self.add(failure.code, record=record)
            return
        self.run_record(root, kind, record)

    def run_record(self, root: Any, kind: str | None, record: int | None) -> None:
        if not self.check_bounds(root, record):
            return
        resolved = kind if kind is not None else self.catalog._detect_kind(root)
        if resolved is None:
            self.add("unknown_artifact_kind", record=record)
            self.deep_scan(root, root, (), record)
            return
        self.kinds.add(resolved)
        try:
            errors = list(self.catalog._validator(resolved).iter_errors(root))
        except RecursionError:
            self.add("artifact_too_deep", record=record)
            return
        for error in errors:
            self.map_error(error, root, record)

    def check_bounds(self, root: Any, record: int | None) -> bool:
        limits = self.limits
        stack: list[tuple[Any, tuple[str | int, ...]]] = [(root, ())]
        while stack:
            value, path = stack.pop()
            if isinstance(value, dict):
                if len(path) >= limits.max_depth:
                    self.add("artifact_too_deep", record=record)
                    return False
                if len(value) > limits.max_items:
                    self.add(
                        "oversized_collection", root=root, path=path, record=record
                    )
                for key, item in value.items():
                    if len(key) > limits.max_string_length:
                        self.add(
                            "oversized_value",
                            root=root,
                            path=(*path, key),
                            record=record,
                        )
                    stack.append((item, (*path, key)))
            elif isinstance(value, list):
                if len(path) >= limits.max_depth:
                    self.add("artifact_too_deep", record=record)
                    return False
                if len(value) > limits.max_items:
                    self.add(
                        "oversized_collection", root=root, path=path, record=record
                    )
                stack.extend((item, (*path, index)) for index, item in enumerate(value))
            elif isinstance(value, str) and len(value) > limits.max_string_length:
                self.add("oversized_value", root=root, path=path, record=record)
        return True

    def deep_scan(
        self,
        root: Any,
        value: Any,
        path: tuple[str | int, ...],
        record: int | None,
    ) -> None:
        stack: list[tuple[Any, tuple[str | int, ...]]] = [(value, path)]
        while stack:
            node, here = stack.pop()
            if isinstance(node, dict):
                for key, item in node.items():
                    code = classify_forbidden_key(key)
                    if code is not None:
                        self.add(code, root=root, path=(*here, key), record=record)
                    stack.append((item, (*here, key)))
            elif isinstance(node, list):
                if _is_numeric_tensor(node):
                    self.add("forbidden_tensor", root=root, path=here, record=record)
                    continue
                stack.extend((item, (*here, index)) for index, item in enumerate(node))
            elif isinstance(node, str):
                code = _classify_string(node)
                if code is not None:
                    self.add(code, root=root, path=here, record=record)

    def map_error(self, error: Any, root: Any, record: int | None) -> None:
        keyword = error.validator
        path = tuple(error.absolute_path)
        value = error.instance
        if keyword == "additionalProperties" and isinstance(value, dict):
            schema = error.schema if isinstance(error.schema, dict) else {}
            declared = schema.get("properties", {})
            for key, item in value.items():
                if key in declared:
                    continue
                code = classify_forbidden_key(key)
                if code is None:
                    code = (
                        "unknown_nested_payload"
                        if isinstance(item, (dict, list))
                        else "unknown_field"
                    )
                self.add(code, root=root, path=(*path, key), record=record)
                self.deep_scan(root, item, (*path, key), record)
            return
        if keyword == "required" and isinstance(value, dict):
            for key in error.validator_value:
                if key not in value:
                    self.add(
                        "missing_required_field",
                        root=root,
                        path=(*path, key),
                        record=record,
                    )
            return
        if keyword == "const" and path and path[-1] == "schema_version":
            self.add("schema_version_drift", root=root, path=path, record=record)
            return
        if keyword in _SIZE_KEYWORDS:
            self.add(_SIZE_KEYWORDS[keyword], root=root, path=path, record=record)
            return
        if keyword in _BOUND_KEYWORDS:
            self.add("value_out_of_bounds", root=root, path=path, record=record)
            return
        if keyword in _VALUE_KEYWORDS or keyword in _SHAPE_KEYWORDS or keyword is None:
            fallback = (
                "value_not_allowed"
                if keyword in _VALUE_KEYWORDS
                else "unexpected_value_type"
            )
            if isinstance(value, (dict, list)):
                self.add("unknown_nested_payload", root=root, path=path, record=record)
                self.deep_scan(root, value, path, record)
            elif isinstance(value, str):
                code = _classify_string(value) or fallback
                self.add(code, root=root, path=path, record=record)
            else:
                self.add(fallback, root=root, path=path, record=record)
            return
        self.add("schema_violation", root=root, path=path, record=record)

    def run_text(self, text: str) -> None:
        for start, end, code in _text_hits(text):
            self.add(code, offset=(start, end))


def _render_pointer(
    root: Any, path: tuple[str | int, ...], safe_segments: frozenset[str]
) -> str:
    parts: list[str] = []
    node = root
    for segment in path:
        if type(segment) is int:
            parts.append(str(segment))
            node = (
                node[segment]
                if isinstance(node, list) and 0 <= segment < len(node)
                else None
            )
            continue
        if segment in safe_segments:
            parts.append(segment)
        else:
            ordinal = None
            if isinstance(node, dict):
                for index, key in enumerate(node):
                    if key == segment:
                        ordinal = index
                        break
            parts.append("*" if ordinal is None else f"*{ordinal}")
        node = node.get(segment) if isinstance(node, dict) else None
    return "".join("/" + part for part in parts)


def _is_number(value: Any) -> bool:
    return type(value) in (int, float)


def _is_numeric_tensor(node: list[Any]) -> bool:
    return bool(node) and all(
        isinstance(row, list) and row and all(_is_number(item) for item in row)
        for row in node
    )


def _contains_credential(value: str) -> bool:
    if _USERINFO_SPAN.search(value):
        return True
    if len(value) < 8:
        return False
    return bool(_credential_offsets(value))


def _credential_offsets(text: str) -> list[tuple[int, int]]:
    return [finding.offset for finding in detect_secrets(text)]


def _classify_string(value: str) -> str | None:
    if _contains_credential(value):
        return "forbidden_credential"
    if (
        _URL_SPAN.search(value)
        or _WWW_SPAN.search(value)
        or _IPV4_SPAN.search(value)
        or _EMAIL_SPAN.search(value)
    ):
        return "forbidden_endpoint"
    stripped = value.strip()
    if (
        (len(stripped) > 1 and stripped.startswith(_PATH_PREFIXES))
        or _POSIX_PATH_SPAN.search(value)
        or _WINDOWS_PATH_SPAN.search(value)
        or _RELATIVE_PATH.fullmatch(stripped)
    ):
        return "forbidden_path"
    if any(character.isspace() for character in value):
        return "forbidden_raw_text"
    return None


def _text_hits(text: str) -> list[tuple[int, int, str]]:
    hits: list[tuple[int, int, str]] = [
        (start, end, "forbidden_credential") for start, end in _credential_offsets(text)
    ]
    hits.extend(
        (match.start(), match.end(), "forbidden_credential")
        for match in _USERINFO_SPAN.finditer(text)
    )
    for pattern in (_URL_SPAN, _WWW_SPAN, _IPV4_SPAN, _EMAIL_SPAN):
        hits.extend(
            (match.start(), match.end(), "forbidden_endpoint")
            for match in pattern.finditer(text)
        )
    for pattern in (_POSIX_PATH_SPAN, _WINDOWS_PATH_SPAN):
        hits.extend(
            (match.start(), match.end(), "forbidden_path")
            for match in pattern.finditer(text)
        )
    for match in _TEXT_ASSIGNMENT.finditer(text):
        code = _FORBIDDEN_KEY_NAMES[match.group(1).casefold()]
        hits.append((match.start(1), match.end(1), code))
    return [hit for hit in hits if hit[0] < hit[1]]


def _format_from_suffix(location: str | bytes) -> str | None:
    name = os.fsdecode(location)
    suffix = os.path.splitext(name)[1].casefold()
    if suffix == ".json":
        return "json"
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix in {".log", ".md", ".text", ".txt"}:
        return "text"
    return None


def _sniff_format(text: str) -> str | None:
    stripped = text.lstrip()
    if not stripped.startswith(("{", "[")):
        return None
    try:
        _parse_json(text)
    except _ParseFailure as failure:
        lines = [line for line in text.split("\n") if line.strip()]
        if (
            failure.code == "malformed_json"
            and len(lines) > 1
            and all(line.lstrip().startswith("{") for line in lines)
        ):
            return "jsonl"
    return "json"


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


__all__ = [
    "ARTIFACT_FORMATS",
    "FEDERATED_UPDATE_COMPATIBILITY_SCHEMA_VERSION",
    "FINDING_CATEGORY_ARTIFACT",
    "FINDING_CATEGORY_FORBIDDEN_DATA",
    "FINDING_CATEGORY_STRUCTURE",
    "MAX_EVIDENCE_BUNDLE_MEMBERS",
    "PRIVATE_ARTIFACT_FINDING_CODES",
    "PRIVATE_ARTIFACT_GUARD_SCHEMA_VERSION",
    "PRIVATE_EVIDENCE_BUNDLE_SCHEMA_VERSION",
    "PrivateArtifactAuditReport",
    "PrivateArtifactAuditSummary",
    "PrivateArtifactCatalog",
    "PrivateArtifactFinding",
    "PrivateArtifactGuardError",
    "PrivateArtifactGuardLimits",
    "audit_private_artifact",
    "audit_private_artifacts",
    "build_federated_update_compatibility",
    "build_federated_update_compatibility_schema",
    "build_private_evidence_bundle",
    "build_private_evidence_bundle_schema",
    "classify_forbidden_key",
    "private_artifact_digest",
    "require_clean_private_artifact",
]
