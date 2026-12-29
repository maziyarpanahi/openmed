"""Offline tests for the data-only Spark NLP compatibility table."""

from importlib import resources

import pytest
from jsonschema import Draft202012Validator

from openmed.interop.bridges.spark_nlp_stage_map import (
    _validated_map,
    load_spark_nlp_stage_map,
    load_spark_nlp_stage_map_schema,
)
from openmed.interop.ingest.pipeline_contracts import PIPELINE_STAGES


def test_shipped_map_validates_against_schema():
    import json

    raw = resources.files("openmed.interop").joinpath(
        "data", "spark_nlp_stage_map.json"
    )
    schema = load_spark_nlp_stage_map_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(json.loads(raw.read_text(encoding="utf-8")))


def test_map_uses_canonical_openmed_stages_and_migration_classes():
    rows = load_spark_nlp_stage_map()
    allowed = {"supported", "adapter_needed", "customer_asset_needed", "unsupported"}
    assert all(row.openmed_stage in (*PIPELINE_STAGES, None) for row in rows.values())
    assert all(row.migration_class in allowed for row in rows.values())
    assert rows["DocumentAssembler"].openmed_stage == "source_adaptation"
    assert (
        rows["SentenceEntityResolverModel"].migration_class == "customer_asset_needed"
    )
    assert rows["TokenAssembler"].openmed_stage is None
    assert "UnknownVendorStage" not in rows


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("openmed_stage", "vendor-stage"),
        ("compatibility_level", "equivalent"),
        ("migration_class", "automatic"),
        ("callable", "vendor.module"),
    ],
)
def test_map_rejects_invalid_values_or_executable_metadata(field, invalid):
    entry = {
        "openmed_stage": "source_adaptation",
        "compatibility_level": "source_migration",
        "migration_class": "supported",
        field: invalid,
    }
    with pytest.raises(ValueError, match="does not match its schema"):
        _validated_map({"DocumentAssembler": entry})
