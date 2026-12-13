"""Versioned OpenMed schema records and JSON Schema loaders."""

from typing import Any

from .span import (
    CURRENT_SCHEMA_VERSION,
    PACKAGED_SCHEMA_ROOT,
    PACKAGED_SCHEMA_SUFFIX,
    SCHEMA_NAMES,
    OpenMedSpan,
    SchemaDriftResult,
    build_packaged_schema_snapshot,
    build_schema_snapshot,
    compare_all_packaged_schema_drift,
    compare_all_schema_drift,
    compare_packaged_schema_drift,
    compare_schema_drift,
    current_schema_version,
    hmac_text_hash,
    load_all_schemas,
    load_packaged_schema,
    load_packaged_schemas,
    load_schema,
    load_schema_bundle,
    load_schema_snapshot,
    packaged_schema_paths,
    schema_aliases,
    schema_fingerprint,
    schema_version_bumped,
    schema_version_of,
)


def load_grounding_snapshot_manifest_schema() -> dict[str, Any]:
    """Load the bundled schema for the local grounding cache manifest.

    Returns:
        The Draft 2020-12 schema for the seven recorded metadata fields.
    """

    return load_packaged_schema(
        "openmed/core/schemas/json/grounding_snapshot_manifest.schema.json"
    )


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "PACKAGED_SCHEMA_ROOT",
    "PACKAGED_SCHEMA_SUFFIX",
    "SCHEMA_NAMES",
    "OpenMedSpan",
    "SchemaDriftResult",
    "build_packaged_schema_snapshot",
    "build_schema_snapshot",
    "compare_all_packaged_schema_drift",
    "compare_all_schema_drift",
    "compare_packaged_schema_drift",
    "compare_schema_drift",
    "current_schema_version",
    "hmac_text_hash",
    "load_all_schemas",
    "load_grounding_snapshot_manifest_schema",
    "load_packaged_schema",
    "load_packaged_schemas",
    "load_schema",
    "load_schema_bundle",
    "load_schema_snapshot",
    "schema_aliases",
    "packaged_schema_paths",
    "schema_fingerprint",
    "schema_version_bumped",
    "schema_version_of",
]
