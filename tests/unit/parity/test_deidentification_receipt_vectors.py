"""Python consumer of the shared kit de-identification receipt vectors."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from openmed.core.portable_policy import (
    PortableDetection,
    decide,
    load_portable_policy,
)
from openmed.core.schemas.policy_receipt import (
    VERIFICATION_REASON_CODES,
    PolicyReceipt,
    PolicyReceiptError,
    verify_policy_receipt,
)
from openmed.service.receipts import receipt_content_digest

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "parity" / "deidentification_receipt_v1.json"
GENERATOR = ROOT / "scripts" / "parity" / "generate_deidentification_receipt_vectors.py"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("receipt_vector_generator", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fixture() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def keys(fixture: dict[str, Any]) -> dict[str, bytes]:
    return {
        item["key_id"]: item["material"].encode(item["encoding"])
        for item in fixture["test_keys"]
    }


def _ids(group: str) -> list[str]:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return [case["id"] for case in document[group]]


def test_fixture_is_current_and_synthetic(fixture: dict[str, Any]) -> None:
    assert _generator().check() == []
    assert fixture["schema"] == "openmed.deidentification_receipt_vectors"
    assert fixture["version"] == 1
    assert fixture["synthetic_only"] is True
    assert all(item["test_only"] is True for item in fixture["test_keys"])
    for group in ("policy_cases", "method_cases", "verification", "invalid"):
        ids = [case["id"] for case in fixture[group]]
        assert ids and len(ids) == len(set(ids)), group


def test_stale_and_missing_fixtures_report_codes(tmp_path: Path) -> None:
    generator = _generator()
    stale = tmp_path / "deidentification_receipt_v1.json"
    stale.write_text("{}\n", encoding="utf-8")

    assert generator.check(stale) == [
        "fixture_stale path=deidentification_receipt_v1.json"
    ]
    assert generator.check(tmp_path / "absent.json") == [
        "fixture_missing path=absent.json"
    ]


@pytest.mark.parametrize("case_id", _ids("policy_cases") + _ids("method_cases"))
def test_receipts_are_canonical_value_free_and_verify(
    fixture: dict[str, Any], keys: dict[str, bytes], case_id: str
) -> None:
    case = next(
        item
        for item in fixture["policy_cases"] + fixture["method_cases"]
        if item["id"] == case_id
    )
    options = next(item for item in fixture["options"] if item["id"] == case["options"])
    receipt = PolicyReceipt.from_json(case["receipt_json"])

    assert receipt.to_json() == case["receipt_json"]
    assert receipt.receipt_digest == case["receipt_digest"]
    assert receipt.receipt_type == fixture["profile"]["receipt_type"]
    assert receipt.source_schema == fixture["profile"]["source_schema"]
    assert dict(receipt.flags) == {"mapping_returned": False}
    for planted in fixture["planted_identifiers"]:
        assert planted not in case["receipt_json"]
    original = case.get("original_text", case.get("text"))
    deidentified = case.get("deidentified_text", case.get("expected_deidentified_text"))
    if "key_id" in options:
        key = keys[options["key_id"]]
        assert verify_policy_receipt(
            case["receipt_json"], key, key_id=options["key_id"]
        ).valid
        assert receipt.digests["input_text"] == receipt_content_digest(
            key, "input_text", original
        )
        assert receipt.digests["output_text"] == receipt_content_digest(
            key, "output_text", deidentified
        )
    else:
        assert receipt.signature is None
        assert "input_text" not in receipt.digests


@pytest.mark.parametrize("case_id", _ids("policy_cases"))
def test_policy_cases_follow_the_portable_engine(
    fixture: dict[str, Any], case_id: str
) -> None:
    case = next(item for item in fixture["policy_cases"] if item["id"] == case_id)
    policy = load_portable_policy(case["profile"])
    outcome = decide(
        policy,
        case["text"],
        [PortableDetection(**item) for item in case["detections"]],
    )
    receipt = PolicyReceipt.from_json(case["receipt_json"])

    assert outcome.result.deidentified_text == case["expected_deidentified_text"]
    assert receipt.policy is not None
    assert receipt.policy.policy_id == policy.name
    assert receipt.policy.digest == policy.digest
    assert receipt.policy.version == str(policy.document["schema_version"])
    assert receipt.counts["entities"] == len(outcome.result.spans)
    for span in outcome.result.spans:
        assert receipt.counts[f"entities.{span.canonical_label}"] >= 1
        assert receipt.counts[f"actions.{span.action}"] >= 1


def test_generator_profile_rebuilds_every_receipt(fixture: dict[str, Any]) -> None:
    generator = _generator()
    options = {item["id"]: item for item in fixture["options"]}
    taxonomy = load_portable_policy("hipaa_safe_harbor").taxonomy

    for case in fixture["method_cases"]:
        receipt = generator.kit_receipt(
            original_text=case["original_text"],
            deidentified_text=case["deidentified_text"],
            spans=[
                (taxonomy.normalize(entity["label"])[0], case["method"])
                for entity in case["entities"]
            ],
            taxonomy_labels=frozenset(taxonomy.labels),
            method=case["method"],
            policy=None,
            options=options[case["options"]],
        )
        assert receipt.to_json() == case["receipt_json"], case["id"]

    assert generator.model_label("OpenMed/Synthetic-PII-Test-v1") == (
        "openmed:synthetic-pii-test-v1"
    )
    assert generator.model_label("synthetic/../weights") == "local"
    assert generator.model_label("/absolute/synthetic") == "local"
    assert generator.model_label(None) is None


@pytest.mark.parametrize("case_id", _ids("verification"))
def test_verification_vectors_match_python(
    fixture: dict[str, Any], keys: dict[str, bytes], case_id: str
) -> None:
    case = next(item for item in fixture["verification"] if item["id"] == case_id)

    outcome = verify_policy_receipt(
        case["json"], keys[case["key"]], key_id=case["expected_key_id"]
    )

    assert outcome.reason_code in VERIFICATION_REASON_CODES
    assert outcome.reason_code == case["reason_code"]
    assert outcome.valid is case["valid"]
    assert outcome.receipt_digest == case["receipt_digest"]


@pytest.mark.parametrize("case_id", _ids("invalid"))
def test_invalid_vectors_fail_with_the_recorded_reason(
    fixture: dict[str, Any], case_id: str
) -> None:
    case = next(item for item in fixture["invalid"] if item["id"] == case_id)

    with pytest.raises(PolicyReceiptError) as raised:
        PolicyReceipt.from_json(case["json"])

    assert raised.value.reason_code == case["reason_code"]
    assert raised.value.field == case["field"]
