"""Typed span evidence in the shared contract lowering (#6007, #6008)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
CODEGEN_DIR = ROOT / "scripts" / "codegen"
SCHEMA_DIR = ROOT / "openmed" / "core" / "schemas" / "json"


def _load(name: str, path: Path) -> ModuleType:
    if str(CODEGEN_DIR) not in sys.path:
        sys.path.insert(0, str(CODEGEN_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract_schema = _load("contract_schema", CODEGEN_DIR / "contract_schema.py")


def _schema_dir(tmp_path: Path, edit: Any = None) -> Path:
    target = tmp_path / "schemas"
    target.mkdir()
    for schema in contract_schema.CORE_SCHEMAS:
        file_name = contract_schema.schema_file_name(schema)
        shutil.copyfile(SCHEMA_DIR / file_name, target / file_name)
    if edit is not None:
        path = target / contract_schema.schema_file_name("span")
        document = json.loads(path.read_text(encoding="utf-8"))
        edit(document)
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    shutil.copyfile(target / "span_v1.schema.json", target / "span.schema.json")
    return target


def _span_v2(document: dict[str, Any]) -> None:
    document["schema_version"] = 2
    document["properties"]["schema_version"]["const"] = 2
    document["properties"]["evidence"] = {
        "type": "array",
        "items": {"$ref": "evidence_ref.schema.json"},
    }


def _field(model: Any, record: str, name: str) -> Any:
    span = next(item for item in model.records if item.name == record)
    return next(field for field in span.fields if field.name == name)


def test_span_evidence_is_the_only_typed_evidence_field() -> None:
    assert [
        (item.schema, item.property, item.legacy_schema_versions)
        for item in contract_schema.EVIDENCE_REF_FIELDS
    ] == [("span", "evidence", (1,))]


def test_opting_in_types_the_4x_mapping_node_without_legacy_versions(
    tmp_path: Path,
) -> None:
    schema_dir = _schema_dir(tmp_path)
    typed = contract_schema.load_contract_model(schema_dir, typed_evidence=True)
    plain = contract_schema.load_contract_model(schema_dir)

    evidence = _field(typed, "Span", "evidence")
    assert evidence.required is True
    assert evidence.type.kind == "evidence_refs"
    assert evidence.type.legacy_schema_versions == ()
    assert _field(plain, "Span", "evidence").type.kind == "json_object"
    # Relation evidence is not span evidence.
    assert _field(typed, "Relation", "evidence").type.kind == "json_object"
    # The schema digest covers the schemas, not the lowering choice.
    assert typed.digest == plain.digest


def test_native_schema_consumes_only_the_known_evidence_definition(
    tmp_path: Path,
) -> None:
    native = contract_schema.load_contract_model(typed_evidence=True)
    assert _field(native, "Span", "evidence").type.legacy_schema_versions == (1,)
    assert native.digest != contract_schema.load_contract_model().digest
    schema_dir = _schema_dir(tmp_path)
    span = json.loads((SCHEMA_DIR / "span.schema.json").read_text(encoding="utf-8"))
    span["$defs"]["evidence_ref"]["properties"]["unexpected"] = {"type": "string"}
    (schema_dir / "span.schema.json").write_text(json.dumps(span), encoding="utf-8")
    with pytest.raises(contract_schema.ContractSchemaError) as raised:
        contract_schema.load_contract_model(schema_dir, typed_evidence=True)
    assert raised.value.code == "evidence_contract_mismatch"


def test_opting_in_types_the_5x_array_node_and_keeps_legacy_versions(
    tmp_path: Path,
) -> None:
    schema_dir = _schema_dir(tmp_path, _span_v2)

    typed = contract_schema.load_contract_model(schema_dir, typed_evidence=True)

    evidence = _field(typed, "Span", "evidence")
    assert evidence.type.kind == "evidence_refs"
    assert evidence.type.legacy_schema_versions == (1,)


def test_emitters_that_do_not_opt_in_fail_closed_on_the_ref_node(
    tmp_path: Path,
) -> None:
    schema_dir = _schema_dir(tmp_path, _span_v2)

    with pytest.raises(contract_schema.ContractSchemaError) as raised:
        contract_schema.load_contract_model(schema_dir)

    assert raised.value.code == "unsupported_keyword"
    assert raised.value.location == "span#/properties/evidence/items"
