"""Offline, metadata-only benchmark manifest tests."""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError, replace
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.core.errors import InputError
from openmed.core.schemas import load_packaged_schema
from openmed.core.schemas.contract_registry import default_schema_contract_registry
from openmed.eval.packs import (
    DEFAULT_RANKING_ORDER,
    BenchmarkPack,
    BenchmarkPackError,
    BenchmarkSource,
    load_pack,
)

SCHEMA = "openmed/core/schemas/json/benchmark_pack.schema.json"
EXAMPLE = files("openmed.eval.packs").joinpath("example.synthetic.json")


@pytest.fixture
def payload():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


@pytest.fixture
def validator():
    schema = load_packaged_schema(SCHEMA)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_example_and_canonical_roundtrip(validator, tmp_path: Path):
    raw = EXAMPLE.read_text(encoding="utf-8")
    path = tmp_path / "pack.json"
    path.write_text(raw, encoding="utf-8")
    pack = load_pack(path)
    assert validator.is_valid(pack.to_dict())
    assert pack.to_json() + "\n" == raw
    assert BenchmarkPack.from_dict(json.loads(pack.to_json())) == pack
    assert pack.ranking_order == DEFAULT_RANKING_ORDER
    assert pack.holdout_commitment_digest == "sha256:" + "b" * 64
    assert isinstance(pack.data_sources, tuple)
    with pytest.raises(FrozenInstanceError):
        pack.pack_id = "other"


def test_default_ranking_and_absent_commitment(payload, validator):
    payload.pop("holdout_commitment_digest")
    payload.pop("ranking_order")
    assert validator.is_valid(payload)
    pack = BenchmarkPack.from_dict(payload)
    assert pack.ranking_order == DEFAULT_RANKING_ORDER
    assert "holdout_commitment_digest" not in pack.to_dict()
    assert BenchmarkPack.from_dict(pack.to_dict()) == pack


@pytest.mark.parametrize(
    ("mutate", "field"),
    [
        (lambda p: p.update(extra="sentinel"), "pack"),
        (
            lambda p: p["data_sources"][0].update(revision="main"),
            "data_sources.revision",
        ),
        (lambda p: p["data_sources"][0].pop("license"), "data_sources.license"),
        (lambda p: p["data_sources"][0].update(license=""), "data_sources.license"),
        (
            lambda p: p["data_sources"][0].update(rows=[{"x": "sentinel"}]),
            "data_sources",
        ),
        (lambda p: p["splits"].update(rows=["sentinel"]), "splits"),
        (
            lambda p: p.update(holdout_commitment_digest=None),
            "holdout_commitment_digest",
        ),
        (
            lambda p: p.update(holdout_commitment_digest="main"),
            "holdout_commitment_digest",
        ),
        (lambda p: p.update(version="latest"), "version"),
        (lambda p: p.update(version="1.2.3-01"), "version"),
        (
            lambda p: p["data_sources"][0].update(revision="a" * 40 + "\n"),
            "data_sources.revision",
        ),
        (lambda p: p.update(schema_version="9.0.0"), "schema_version"),
        (lambda p: p.update(label_space=["NAME", "NAME"]), "label_space"),
        (lambda p: p.update(ranking_order=["recall:sideways"]), "ranking_order"),
        (lambda p: p.update(data_sources=[]), "data_sources"),
    ],
)
def test_invalid_shape_rejected_by_schema_and_loader(payload, validator, mutate, field):
    mutate(payload)
    assert not validator.is_valid(payload)
    with pytest.raises(BenchmarkPackError) as caught:
        BenchmarkPack.from_dict(payload)
    assert caught.value.field == field
    assert isinstance(caught.value, InputError)
    assert "sentinel" not in str(caught.value) + repr(caught.value.details)


def test_credentialed_source_reference_only(payload, validator):
    source = payload["data_sources"][0]
    source.update(dataset="i2b2", license="i2b2-DBMI-DUA")
    assert not validator.is_valid(payload)
    with pytest.raises(BenchmarkPackError, match="data_sources.access"):
        BenchmarkPack.from_dict(payload)
    source["access"] = "user-supplied"
    assert validator.is_valid(payload)
    assert BenchmarkPack.from_dict(payload).data_sources[0].access == "user-supplied"
    source["rows"] = [{"text": "synthetic-canary"}]
    assert not validator.is_valid(payload)
    with pytest.raises(BenchmarkPackError, match="unknown_field"):
        BenchmarkPack.from_dict(payload)


@pytest.mark.parametrize(
    ("dataset", "license_id"),
    [
        ("i2b2-2010", "i2b2-DBMI-DUA"),
        ("n2c2", "n2c2-DBMI-DUA"),
        ("mimic-iv", "test-DUA"),
        ("local/MIMIC", "test-DUA"),
    ],
)
def test_known_credentialed_sources_cannot_be_public(payload, dataset, license_id):
    source = payload["data_sources"][0]
    source.update(dataset=dataset, access="public", license=license_id)
    with pytest.raises(BenchmarkPackError, match="user_supplied_required"):
        BenchmarkPack.from_dict(payload)


def test_catalog_cannot_be_relabelled(payload):
    payload["data_sources"][0].update(dataset="i2b2", access="public")
    with pytest.raises(BenchmarkPackError, match="catalog_license_mismatch"):
        BenchmarkPack.from_dict(payload)


def test_semantic_validation_and_direct_constructor(payload):
    pack = BenchmarkPack.from_dict(payload)
    with pytest.raises(BenchmarkPackError, match="split_must_differ"):
        replace(pack.splits, sealed_test=pack.splits.public_dev)
    with pytest.raises(BenchmarkPackError, match="duplicate_metric"):
        replace(pack, ranking_order=("recall:asc", "recall:desc"))
    with pytest.raises(BenchmarkPackError, match="immutable_revision_required"):
        replace(pack.data_sources[0], revision="master")
    with pytest.raises(BenchmarkPackError, match="user_supplied_required"):
        BenchmarkSource(
            "restricted", "golden", "loader", "a" * 40, "source-DUA", "public"
        )
    # Copies returned by the serializer cannot mutate the frozen records.
    copied = pack.to_dict()
    copied["data_sources"][0]["dataset"] = "other"
    assert pack.to_dict() == payload
    source = copy.deepcopy(payload["data_sources"][0])
    payload["data_sources"].append(source)
    with pytest.raises(BenchmarkPackError, match="duplicate_source"):
        BenchmarkPack.from_dict(payload)


def test_duplicate_json_key_and_unreadable_path(tmp_path: Path):
    path = tmp_path / "private_path_canary"
    path.write_text('{"secret_canary":1,"secret_canary":2}', encoding="utf-8")
    with pytest.raises(BenchmarkPackError, match="duplicate_key") as caught:
        load_pack(path)
    assert "secret_canary" not in str(caught.value) + repr(caught.value.details)
    path.unlink()
    with pytest.raises(BenchmarkPackError, match="unreadable_manifest") as caught:
        load_pack(path)
    assert "private_path_canary" not in str(caught.value)
    assert caught.value.__context__ is None


def test_schema_registered_with_packaged_resource():
    registry = default_schema_contract_registry()
    contract = registry.contract("benchmark_pack")
    assert contract.owner == "evaluation"
    assert contract.kind == "file"
    assert contract.declared_version == "1.0.0"
    assert registry.resolve(contract.schema_id) == contract
    assert contract.source == SCHEMA
    assert contract.load_schema() == load_packaged_schema(SCHEMA)
    assert registry.check() == ()


def test_semver_prerelease_and_build_are_valid(payload, validator):
    payload["version"] = "1.2.3-rc.1+build.2026"
    assert validator.is_valid(payload)
    assert BenchmarkPack.from_dict(payload).version == payload["version"]
