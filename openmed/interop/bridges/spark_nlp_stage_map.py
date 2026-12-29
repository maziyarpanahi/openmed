"""Load data-only migration hints for public Spark NLP stage identifiers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Any

from jsonschema import Draft202012Validator

from openmed.interop.ingest.pipeline_contracts import PIPELINE_STAGES


@dataclass(frozen=True, slots=True)
class SparkNlpStageMapping:
    """One planning classification, not a runnable stage or model identity."""

    openmed_stage: str | None
    compatibility_level: str
    migration_class: str


def load_spark_nlp_stage_map_schema() -> dict[str, Any]:
    """Read the packaged JSON Schema for the compatibility map."""
    schema = resources.files("openmed.core").joinpath(
        "schemas", "json", "spark_nlp_stage_map.schema.json"
    )
    return json.loads(schema.read_text(encoding="utf-8"))


def _reject_duplicates(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError("Spark NLP stage map contains a duplicate key")
        result[key] = value
    return result


def _validated_map(value: object) -> Mapping[str, SparkNlpStageMapping]:
    validator = Draft202012Validator(load_spark_nlp_stage_map_schema())
    if not validator.is_valid(value) or not isinstance(value, dict):
        raise ValueError("Spark NLP stage map does not match its schema")
    result: dict[str, SparkNlpStageMapping] = {}
    for source, entry in value.items():
        stage = entry["openmed_stage"]
        if stage is not None and stage not in PIPELINE_STAGES:
            raise ValueError("Spark NLP stage map names an unknown OpenMed stage")
        result[source] = SparkNlpStageMapping(
            openmed_stage=stage,
            compatibility_level=entry["compatibility_level"],
            migration_class=entry["migration_class"],
        )
    return MappingProxyType(result)


@lru_cache(maxsize=1)
def load_spark_nlp_stage_map() -> Mapping[str, SparkNlpStageMapping]:
    """Return immutable planning hints; never import Spark NLP or run a stage."""
    asset = resources.files("openmed.interop").joinpath(
        "data", "spark_nlp_stage_map.json"
    )
    text = asset.read_text(encoding="utf-8")
    return _validated_map(json.loads(text, object_pairs_hook=_reject_duplicates))
