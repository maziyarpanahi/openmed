"""Test the closed, synthetic benchmark submission wire contract."""

import json
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.core.schemas.contract_registry import default_schema_contract_registry
from openmed.eval.submission import (
    SCHEMA_ID,
    BenchmarkSubmission,
    BenchmarkSubmissionError,
)


@pytest.fixture
def example():
    path = Path(__file__).parents[2] / "fixtures" / "benchmark_submission.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_example_schema_and_canonical_roundtrip(example):
    schema = json.loads(
        resources.files("openmed.core.schemas.json")
        .joinpath("benchmark_submission.schema.json")
        .read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(example)
    original = BenchmarkSubmission.from_dict(example)
    restored = BenchmarkSubmission.from_json(original.to_json())
    assert restored == original
    assert restored.to_dict() == example
    assert restored.digest == original.digest
    assert len(original.digest) == 71
    assert BenchmarkSubmission.from_json(json.dumps(example)).digest == original.digest


@pytest.mark.parametrize(
    "field,value",
    [
        ("free_text", "synthetic prohibited text"),
        ("submitter", "opaque\n"),
        ("pack_version", "latest"),
        ("prediction_cassette_ref", "../synthetic"),
        ("sealed_manifest_digest", "latest"),
    ],
)
def test_invalid_fields_are_rejected(example, field, value):
    example[field] = value
    with pytest.raises(BenchmarkSubmissionError, match="^invalid_submission$"):
        BenchmarkSubmission.from_dict(example)


def test_branch_revision_and_nested_free_text_are_rejected(example):
    example["system_card"]["revision"] = "main"
    with pytest.raises(BenchmarkSubmissionError):
        BenchmarkSubmission.from_dict(example)
    example["system_card"]["revision"] = "a" * 40
    example["conflict_of_interest"]["notes"] = "synthetic"
    with pytest.raises(BenchmarkSubmissionError):
        BenchmarkSubmission.from_dict(example)


def test_missing_conflict_declared_is_rejected(example):
    del example["conflict_of_interest"]["declared_conflict"]
    with pytest.raises(BenchmarkSubmissionError):
        BenchmarkSubmission.from_dict(example)


def test_maintainer_uses_same_contract(example):
    standard = BenchmarkSubmission.from_dict(example)
    example["conflict_of_interest"]["maintainer_submission"] = True
    example["conflict_of_interest"]["declared_conflict"] = True
    maintainer = BenchmarkSubmission.from_dict(example)
    assert maintainer.schema_version == standard.schema_version
    assert maintainer.conflict_of_interest.maintainer_submission
    assert maintainer.digest != standard.digest


def test_reject_duplicate_keys():
    with pytest.raises(BenchmarkSubmissionError, match="duplicate_submission_key"):
        BenchmarkSubmission.from_json('{"pack_id":"one","pack_id":"two"}')


def test_registry_has_packaged_contract():
    registry = default_schema_contract_registry()
    contract = registry.resolve(SCHEMA_ID)
    assert contract.name == "benchmark_submission"
    assert contract.version == "1.0.0"
    assert registry.check() == ()


def test_integral_json_number_has_same_digest(example):
    expected = BenchmarkSubmission.from_dict(example).digest
    example["system_card"]["parameter_count"] = 1000.0
    assert BenchmarkSubmission.from_dict(example).digest == expected


def test_public_error_uses_input_error_taxonomy(example):
    from openmed.core.errors import InputError, OpenMedError

    example["unexpected"] = "synthetic"
    with pytest.raises(InputError) as caught:
        BenchmarkSubmission.from_dict(example)
    assert isinstance(caught.value, OpenMedError)
    assert caught.value.code == "input_error"
    assert "synthetic" not in str(caught.value)
