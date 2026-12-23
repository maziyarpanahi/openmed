"""The route-table file format: registered JSON Schema and pointer errors."""

from __future__ import annotations

import copy
import json
import pickle
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from jsonschema.validators import validator_for

from openmed.core.schemas import (
    SCHEMA_NAMES,
    build_packaged_schema_snapshot,
    compare_packaged_schema_drift,
    compare_schema_drift,
    load_all_schemas,
    load_schema,
    load_schema_snapshot,
)
from openmed.core.schemas.contract_registry import (
    SchemaContractRegistry,
    default_schema_contract_registry,
)
from openmed.service.model_router import (
    MAX_ROUTE_TABLE_BYTES,
    ROUTE_TABLE_REASON_CODES,
    ROUTE_TABLE_SCHEMA_ID,
    SCHEMA_ERROR_CODES,
    ModelRouteError,
    RouteContext,
    RouteTable,
    route_table_schema,
    route_table_schema_error,
)
from openmed.service.model_router.schema import (
    ROUTE_TABLE_SCHEMA_NAME,
    ROUTE_TABLE_SCHEMA_PATH,
    json_pointer,
    register_schema_contracts,
)

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "docs" / "serving" / "egress-policy.md"
SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"

LOCAL = {
    "provider_id": "local-summarizer",
    "api_shape": "openmed_local",
    "egress_class": "local_only",
}
REMOTE = {
    "provider_id": "hosted-chat",
    "api_shape": "openai_chat",
    "egress_class": "public_internet",
    "endpoint": "https://llm.example.com/v1/chat/completions",
}
ROUTE = {
    "route_id": "proxy-summaries",
    "surface": "proxy",
    "tasks": ["summarize"],
    "models": ["summarizer"],
    "providers": ["local-summarizer"],
    "data_class": "redacted_text",
}


def _document(**overrides: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": 1,
        "providers": [copy.deepcopy(LOCAL), copy.deepcopy(REMOTE)],
        "routes": [copy.deepcopy(ROUTE)],
    }
    document.update(overrides)
    return document


def _refusal(document: Any) -> ModelRouteError:
    with pytest.raises(ModelRouteError) as excinfo:
        RouteTable.from_mapping(document)
    return excinfo.value


def _doc_tables() -> list[str]:
    return re.findall(r"```toml\n(.*?)```", DOC.read_text(encoding="utf-8"), re.S)


def test_schema_is_bundled_registered_and_versioned() -> None:
    schema = load_schema(ROUTE_TABLE_SCHEMA_NAME)

    validator_for(schema).check_schema(schema)
    assert ROUTE_TABLE_SCHEMA_NAME in SCHEMA_NAMES
    assert schema["$id"] == ROUTE_TABLE_SCHEMA_ID
    assert schema["$id"] == (
        "https://openmed.life/schemas/model_route_table.schema.json"
    )
    assert schema["schema_version"] == 1
    assert schema["properties"]["schema_version"]["const"] == 1
    assert route_table_schema() == schema


def test_schema_is_in_the_contract_registry() -> None:
    contract = default_schema_contract_registry().resolve(ROUTE_TABLE_SCHEMA_ID)

    assert contract.name == ROUTE_TABLE_SCHEMA_NAME
    assert contract.kind == "file"
    assert contract.source == ROUTE_TABLE_SCHEMA_PATH
    assert contract.owner == "model-router"
    assert contract.stability == "experimental"
    assert contract.version == "1.0.0"
    isolated = SchemaContractRegistry()
    register_schema_contracts(isolated)
    assert isolated.check() == ()
    assert not [
        finding
        for finding in default_schema_contract_registry().check()
        if finding.name == ROUTE_TABLE_SCHEMA_NAME
    ]


def test_committed_fingerprints_cover_the_schema() -> None:
    schemas = load_all_schemas()

    core = compare_schema_drift(
        ROUTE_TABLE_SCHEMA_NAME, schemas[ROUTE_TABLE_SCHEMA_NAME]
    )
    committed = json.loads(
        (ROOT / "scripts" / "release" / "schema_fingerprints.json").read_text(
            encoding="utf-8"
        )
    )
    packaged = compare_packaged_schema_drift(
        ROUTE_TABLE_SCHEMA_PATH,
        schemas[ROUTE_TABLE_SCHEMA_NAME],
        snapshot=committed,
    )

    assert core.fingerprint == core.snapshot_fingerprint
    assert packaged.fingerprint == packaged.snapshot_fingerprint
    assert (
        load_schema_snapshot()[ROUTE_TABLE_SCHEMA_NAME]["fingerprint"]
        == (build_packaged_schema_snapshot()[ROUTE_TABLE_SCHEMA_PATH]["fingerprint"])
    )


def test_fingerprint_mismatch_fails_the_drift_check() -> None:
    changed = copy.deepcopy(load_schema(ROUTE_TABLE_SCHEMA_NAME))
    del changed["properties"]["routes"]

    result = compare_schema_drift(ROUTE_TABLE_SCHEMA_NAME, changed)

    assert result.fingerprint != result.snapshot_fingerprint
    assert result.breaking_change is True
    assert result.removed_properties == ("routes",)


@pytest.mark.parametrize("index", range(2))
def test_docs_example_tables_validate(index: int) -> None:
    tables = _doc_tables()
    assert len(tables) == 2

    table = RouteTable.from_toml(tables[index])

    assert table.routes
    assert route_table_schema_error(tomllib.loads(tables[index])) is None


def test_docs_example_tables_route_as_described() -> None:
    local_only, mixed = (RouteTable.from_toml(text) for text in _doc_tables())

    raw = RouteContext(
        surface="proxy", task="extract", model="any", data_class="raw_text"
    )
    assert local_only.resolve(raw).provider_id == "local-deid"

    chat = {"surface": "gateway", "task": "chat", "model": "hosted-model"}
    redacted = mixed.resolve(
        RouteContext(**chat, data_class="redacted_text", tripwire_passed=True)
    )
    assert redacted.provider_id == "hosted-chat"
    assert mixed.resolve(RouteContext(**chat, data_class="raw_text")).provider_id == (
        "local-summarizer"
    )


def test_unknown_keys_fail_with_their_json_pointer() -> None:
    route = {**ROUTE, "fallback": "hosted-chat"}
    provider = {**LOCAL, "region": "synthetic"}

    assert _refusal(_document(routes=[route])).pointer == "/routes/0/fallback"
    error = _refusal(_document(providers=[LOCAL, {**REMOTE}, provider]))
    assert (error.reason_code, error.pointer) == (
        "unknown_field",
        "/providers/2/region",
    )
    error = _refusal(_document(default_route="proxy-summaries"))
    assert (error.reason_code, error.pointer) == ("unknown_field", "/default_route")


def test_missing_egress_class_fails_with_its_json_pointer() -> None:
    remote = {key: value for key, value in REMOTE.items() if key != "egress_class"}

    error = _refusal(_document(providers=[LOCAL, remote]))

    assert error.reason_code == "missing_field"
    assert error.pointer == "/providers/1/egress_class"
    assert str(error) == (
        "Model route table refused: missing_field at /providers/1/egress_class"
    )
    assert error.details == {
        "reason_code": "missing_field",
        "pointer": "/providers/1/egress_class",
    }


@pytest.mark.parametrize(
    ("overrides", "reason", "pointer"),
    [
        ({"schema_version": 2}, "invalid_value", "/schema_version"),
        ({"providers": "local"}, "invalid_type", "/providers"),
        (
            {"providers": [{**LOCAL, "egress_class": "anywhere"}]},
            "invalid_value",
            "/providers/0/egress_class",
        ),
        (
            {"providers": [{**LOCAL, "api_shape": "grpc"}]},
            "invalid_value",
            "/providers/0/api_shape",
        ),
        (
            {"routes": [{**ROUTE, "surface": "fax"}]},
            "invalid_value",
            "/routes/0/surface",
        ),
        ({"routes": [{**ROUTE, "tasks": []}]}, "invalid_value", "/routes/0/tasks"),
        (
            {"routes": [{**ROUTE, "tasks": ["summarize", "summarize"]}]},
            "duplicate_value",
            "/routes/0/tasks",
        ),
        (
            {"routes": [{**ROUTE, "models": [SENTINEL + " note"]}]},
            "invalid_value",
            "/routes/0/models/0",
        ),
        (
            {"routes": [{**ROUTE, "allow_raw_text": "yes"}]},
            "invalid_type",
            "/routes/0/allow_raw_text",
        ),
        (
            {"routes": [ROUTE, {**ROUTE, "route_id": "Second Route"}]},
            "invalid_value",
            "/routes/1/route_id",
        ),
    ],
    ids=[
        "version",
        "providers-type",
        "egress-class",
        "api-shape",
        "surface",
        "empty-tasks",
        "duplicate-task",
        "model-alias",
        "allow-raw-text",
        "route-id",
    ],
)
def test_schema_errors_name_the_field_never_the_value(
    overrides: dict[str, Any], reason: str, pointer: str
) -> None:
    error = _refusal(_document(**overrides))

    assert (error.reason_code, error.pointer) == (reason, pointer)
    assert reason in SCHEMA_ERROR_CODES <= ROUTE_TABLE_REASON_CODES
    rendered = str(error) + json.dumps(error.details) + repr(error)
    assert SENTINEL not in rendered
    assert "Second Route" not in rendered


def test_unknown_key_that_is_not_an_identifier_is_not_echoed() -> None:
    route = {**ROUTE, SENTINEL + " please": True}

    error = _refusal(_document(routes=[route]))

    assert (error.reason_code, error.pointer) == ("unknown_field", "/routes/0")
    assert SENTINEL not in str(error) + json.dumps(error.details)


def test_endpoint_values_never_reach_errors() -> None:
    provider = {
        **REMOTE,
        "egress_class": "loopback",
        "endpoint": f"https://{SENTINEL.lower()}.example.com",
    }

    error = _refusal(_document(providers=[LOCAL, provider]))

    assert (error.reason_code, error.pointer) == (
        "egress_class_mismatch",
        "/providers/1/egress_class",
    )
    assert SENTINEL.lower() not in str(error).lower()


@pytest.mark.parametrize(
    ("overrides", "reason", "pointer"),
    [
        (
            {"providers": [LOCAL, {**LOCAL}]},
            "duplicate_provider",
            "/providers/1/provider_id",
        ),
        (
            {"providers": [{**LOCAL, "endpoint": "http://127.0.0.1:9"}]},
            "local_only_has_endpoint",
            "/providers/0/endpoint",
        ),
        (
            {"routes": [{**ROUTE, "providers": ["local-summarizer", "missing"]}]},
            "provider_not_declared",
            "/routes/0/providers/1",
        ),
        ({"routes": [ROUTE, ROUTE]}, "duplicate_route", "/routes/1/route_id"),
        (
            {
                "routes": [
                    {
                        **ROUTE,
                        "providers": ["local-summarizer", "hosted-chat"],
                        "data_class": "raw_text",
                    }
                ]
            },
            "raw_text_to_remote_provider",
            "/routes/0/providers/1",
        ),
        (
            {"routes": [{**ROUTE, "allow_raw_text": True}]},
            "raw_text_flag_mismatch",
            "/routes/0/allow_raw_text",
        ),
        (
            {"routes": [{**ROUTE, "models": ["*", "summarizer"]}]},
            "invalid_model_alias",
            "/routes/0/models",
        ),
    ],
    ids=[
        "duplicate-provider",
        "local-endpoint",
        "undeclared-provider",
        "duplicate-route",
        "raw-to-remote",
        "raw-flag",
        "wildcard-mix",
    ],
)
def test_semantic_errors_carry_a_pointer(
    overrides: dict[str, Any], reason: str, pointer: str
) -> None:
    error = _refusal(_document(**overrides))

    assert (error.reason_code, error.pointer) == (reason, pointer)
    assert reason in ROUTE_TABLE_REASON_CODES


def test_first_problem_in_pointer_order_is_reported() -> None:
    document = _document(
        providers=[LOCAL, {**REMOTE, "egress_class": "anywhere"}],
        routes=[{**ROUTE, "surface": "fax"}],
    )
    document["providers"][0] = {**LOCAL, "api_shape": "grpc"}

    for _ in range(3):
        assert route_table_schema_error(document) == (
            "invalid_value",
            "/providers/0/api_shape",
        )

    document["providers"] = [{**LOCAL} for _ in range(11)]
    document["providers"][10]["api_shape"] = "grpc"
    document["providers"][2]["egress_class"] = "anywhere"
    assert route_table_schema_error(document) == (
        "invalid_value",
        "/providers/2/egress_class",
    )


def test_schema_version_is_optional() -> None:
    document = _document()
    del document["schema_version"]

    assert route_table_schema_error(document) is None
    assert RouteTable.from_mapping(document).digest == (
        RouteTable.from_mapping(_document()).digest
    )
    assert RouteTable.from_mapping({}).routes == ()


def test_from_file_loads_toml_and_json(tmp_path: Path) -> None:
    toml_path = tmp_path / "routes.toml"
    toml_path.write_text(_doc_tables()[1], encoding="utf-8")
    json_path = tmp_path / "routes.JSON"
    json_path.write_text(json.dumps(_document()), encoding="utf-8")

    assert (
        RouteTable.from_file(toml_path).digest
        == RouteTable.from_toml(_doc_tables()[1]).digest
    )
    assert RouteTable.from_file(str(json_path)).digest == (
        RouteTable.from_mapping(_document()).digest
    )


def test_from_file_refusals_carry_no_path_or_content(tmp_path: Path) -> None:
    secret_dir = tmp_path / SENTINEL
    secret_dir.mkdir()
    cases = {
        "routes.yaml": ("x: 1", "unsupported_route_table_format"),
        "bad.toml": (f'providers = "{SENTINEL}', "invalid_toml"),
        "bad.json": ('{"providers": ', "invalid_json"),
        "binary.toml": (b"\xff\xfe\x00", "route_table_unreadable"),
        "big.toml": ("#" * (MAX_ROUTE_TABLE_BYTES + 1), "route_table_too_large"),
    }
    for name, (content, reason) in cases.items():
        path = secret_dir / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        with pytest.raises(ModelRouteError) as excinfo:
            RouteTable.from_file(path)
        assert excinfo.value.reason_code == reason
        assert SENTINEL not in str(excinfo.value)
        assert SENTINEL not in json.dumps(excinfo.value.details)

    with pytest.raises(ModelRouteError) as excinfo:
        RouteTable.from_file(secret_dir / "missing.toml")
    assert excinfo.value.reason_code == "route_table_unreadable"
    assert SENTINEL not in str(excinfo.value)


def test_from_toml_refuses_non_text() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        RouteTable.from_toml(b"schema_version = 1")  # type: ignore[arg-type]

    assert excinfo.value.reason_code == "invalid_toml"


def test_pointer_helpers_and_error_round_trip() -> None:
    assert json_pointer([]) == ""
    assert json_pointer(["routes", 0, "a/b~c"]) == "/routes/0/a~1b~0c"
    error = ModelRouteError("missing_field", pointer="/providers/1/egress_class")
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.reason_code, restored.pointer) == (
        "missing_field",
        "/providers/1/egress_class",
    )
    assert ModelRouteError("missing_field", pointer="/a b").pointer is None
    assert ModelRouteError("invalid_type", pointer="").pointer == ""
    assert str(ModelRouteError("invalid_type", pointer="")) == (
        "Model route table refused: invalid_type at the document root"
    )
