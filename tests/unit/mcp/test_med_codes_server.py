"""Offline tests for the PHI-free med-codes MCP server."""

from __future__ import annotations

import asyncio
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from openmed.core.errors import ConfigurationError
from openmed.mcp.med_codes.tools import (
    MED_CODES_REGISTRY,
    PHI_CAPABLE,
    PHI_FREE,
    MedCodesToolRegistry,
    MedCodesToolSpec,
    call_med_codes_tool,
)
from openmed.mcp.med_codes.vocabularies import (
    MedCodesVocabularies,
    load_code_table,
    load_vocabularies,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "mcp" / "med_codes" / "icd10cm_projection.csv"
TOOL_NAMES = {
    "list_vocabularies",
    "lookup_code",
    "validate_code",
    "code_ancestors",
    "code_children",
    "crosswalk_code",
    "search_terms",
}

ICD10CM_ORDER = "\n".join(
    f"{order:05d} {code:<7} {flag} {short:<60} {long}"
    for order, code, flag, short, long in (
        (1, "A00", 0, "Cholera", "Cholera"),
        (2, "A000", 1, "Cholera due to V cholerae 01, biovar cholerae", "Cholera A"),
        (3, "A001", 1, "Cholera due to V cholerae 01, biovar eltor", "Cholera B"),
        (4, "A009", 1, "Cholera, unspecified", "Cholera, unspecified"),
    )
)
HPO_OBO = """format-version: 1.2

[Term]
id: HP:0000001
name: All

[Term]
id: HP:0000118
name: Phenotypic abnormality
is_a: HP:0000001 ! All

[Term]
id: HP:0025142
name: Constitutional symptom
is_a: HP:0000118 ! Phenotypic abnormality

[Term]
id: HP:0001945
name: Fever
synonym: "Pyrexia" EXACT []
synonym: "Hyperthermia" RELATED []
is_a: HP:0025142 ! Constitutional symptom
is_a: HP:0000118 ! Phenotypic abnormality

[Term]
id: HP:0009999
name: Obsolete synthetic term
is_obsolete: true

[Typedef]
id: part_of
name: part of
"""
RXNCONSO = "\n".join(
    "|".join(fields)
    for fields in (
        ["900001", "ENG", "", "", "", "", "", "", "", "", "", "RXNORM", "IN"]
        + ["900001", "synthamine", "", "N", ""],
        ["900002", "ENG", "", "", "", "", "", "", "", "", "", "RXNORM", "SCD"]
        + ["900002", "synthamine 10 MG Oral Tablet", "", "N", ""],
        ["900002", "ENG", "", "", "", "", "", "", "", "", "", "RXNORM", "SY"]
        + ["900002", "synthamine 10mg tab", "", "N", ""],
        ["900003", "ENG", "", "", "", "", "", "", "", "", "", "SNOMEDCT_US", "PT"]
        + ["900003", "restricted source row", "", "N", ""],
        ["900004", "ENG", "", "", "", "", "", "", "", "", "", "RXNORM", "IN"]
        + ["900004", "suppressed synthamine", "", "O", ""],
    )
)


@pytest.fixture(scope="module")
def vocabularies() -> MedCodesVocabularies:
    return load_vocabularies({"icd10cm": FIXTURE})


def _call(vocabularies: MedCodesVocabularies, name: str, **arguments: Any):
    return call_med_codes_tool(vocabularies, name, arguments)


# --- registry -------------------------------------------------------------


def test_registry_holds_only_phi_free_read_only_closed_world_tools() -> None:
    specs = MED_CODES_REGISTRY.specs()

    assert {spec.name for spec in specs} == TOOL_NAMES
    for spec in specs:
        assert spec.data_class == PHI_FREE
        assert spec.annotations() == {
            "title": spec.title,
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        }


@pytest.mark.parametrize(
    "overrides",
    [
        {"data_class": PHI_CAPABLE},
        {"read_only": False},
        {"destructive": True},
        {"open_world": True},
    ],
)
def test_registry_refuses_tools_that_are_not_phi_free_and_read_only(
    overrides: dict[str, Any],
) -> None:
    registry = MedCodesToolRegistry()
    spec = MedCodesToolSpec(
        name="synthetic_tool",
        title="Synthetic",
        description="Synthetic negative control.",
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        **overrides,
    )

    with pytest.raises(ConfigurationError):
        registry.register(spec, lambda vocabularies, arguments: {})
    assert registry.specs() == ()


def test_registry_refuses_duplicate_names() -> None:
    registry = MedCodesToolRegistry()
    spec = MED_CODES_REGISTRY.specs()[0]
    registry.register(spec, lambda vocabularies, arguments: {})

    with pytest.raises(ConfigurationError):
        registry.register(spec, lambda vocabularies, arguments: {})


# --- restricted vocabularies ----------------------------------------------


@pytest.mark.parametrize("system", ["snomed", "SNOMED-CT", "cpt", "umls"])
def test_restricted_systems_are_refused(system: str, tmp_path: Path) -> None:
    release = tmp_path / "release.csv"
    release.write_text("code,display\n0001,Synthetic\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as raised:
        load_code_table(system, release)

    assert "Restricted-license" in str(raised.value)
    assert str(tmp_path) not in str(raised.value)


def test_registering_a_restricted_license_grounding_loader_still_fails() -> None:
    from openmed.clinical.grounding.registry import (
        RestrictedVocabularyLoaderError,
        VocabularyLoaderRegistry,
    )

    class _RestrictedLoader:
        system_uri = "http://snomed.info/sct"
        redistributable = False

        def load(self):  # pragma: no cover - registration never loads
            return {}

    with pytest.raises(RestrictedVocabularyLoaderError):
        VocabularyLoaderRegistry().register(_RestrictedLoader())


def test_unsupported_system_and_bad_files_fail_without_paths(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    unknown_format = tmp_path / "release.xml"
    unknown_format.write_text("<codes/>", encoding="utf-8")
    empty = tmp_path / "empty.csv"
    empty.write_text("code,display\n", encoding="utf-8")

    for system, path in (
        ("synthetic-system", FIXTURE),
        ("icd10cm", missing),
        ("icd10cm", unknown_format),
        ("icd10cm", empty),
    ):
        with pytest.raises(ConfigurationError) as raised:
            load_code_table(system, path)
        assert str(tmp_path) not in str(raised.value)
        assert str(raised.value.details.get("setting")) == "vocabulary"


def test_each_system_loads_once() -> None:
    table = load_code_table("icd10cm", FIXTURE)

    with pytest.raises(ConfigurationError):
        MedCodesVocabularies([table, table])


# --- lookups on the synthetic ICD-10-CM projection ------------------------


def test_lookup_returns_code_info_and_hierarchy(vocabularies) -> None:
    payload, is_error = _call(
        vocabularies, "lookup_code", system="icd10cm", code="e119"
    )

    assert is_error is False
    assert payload == {
        "system": "icd10cm",
        "code": "E11.9",
        "found": True,
        "display": "Type 2 diabetes mellitus without complications",
        "billable": True,
        "parent_codes": ["E11"],
        "child_count": 0,
        "synonyms": ["Type 2 diabetes", "Adult-onset diabetes"],
    }


def test_unknown_code_is_not_found_rather_than_an_error(vocabularies) -> None:
    payload, is_error = _call(
        vocabularies, "lookup_code", system="ICD-10-CM", code="E11.99"
    )

    assert is_error is False
    assert payload == {"system": "icd10cm", "code": "E11.99", "found": False}


def test_ancestors_are_nearest_first(vocabularies) -> None:
    payload, _ = _call(vocabularies, "code_ancestors", system="icd10cm", code="E11.65")

    assert [item["code"] for item in payload["ancestors"]] == ["E11.6", "E11"]
    assert payload["found"] is True


def test_children_come_from_derived_parents(vocabularies) -> None:
    payload, _ = _call(vocabularies, "code_children", system="icd10cm", code="E11")

    assert payload["children"] == [
        {
            "code": "E11.6",
            "display": "Type 2 diabetes mellitus with other specified complications",
            "billable": False,
        },
        {
            "code": "E11.9",
            "display": "Type 2 diabetes mellitus without complications",
            "billable": True,
        },
    ]


@pytest.mark.parametrize(
    ("code", "billable_only", "valid", "reason"),
    [
        ("E11.9", False, True, "valid"),
        ("E11", False, True, "valid"),
        ("E11", True, False, "not_billable"),
        ("E11.65", True, True, "valid"),
        ("Z99.99", False, False, "unknown_code"),
    ],
)
def test_validate_code(vocabularies, code, billable_only, valid, reason) -> None:
    payload, is_error = _call(
        vocabularies,
        "validate_code",
        system="icd10cm",
        code=code,
        billable_only=billable_only,
    )

    assert is_error is False
    assert (payload["valid"], payload["reason"]) == (valid, reason)


def test_list_vocabularies_reports_counts_and_digests(vocabularies) -> None:
    payload, _ = _call(vocabularies, "list_vocabularies")

    (table,) = payload["vocabularies"]
    assert table["system"] == "icd10cm"
    assert table["system_uri"] == "http://hl7.org/fhir/sid/icd-10-cm"
    assert table["source"] == "user_supplied"
    assert table["code_count"] == 7
    assert table["hierarchy"] is True
    assert table["digest"].startswith("sha256:")
    assert {item["license"] for item in payload["crosswalks"]} == {"CC0-1.0"}
    assert str(FIXTURE.parent) not in json.dumps(payload)


# --- search and crosswalks ------------------------------------------------


def test_search_ranks_exact_then_prefix_then_contains(vocabularies) -> None:
    payload, _ = _call(vocabularies, "search_terms", term="type 2 diabetes")

    results = [(item["code"], item["match"]) for item in payload["results"]]
    assert results[0] == ("E11.9", "exact")
    assert ("E11", "prefix") in results
    assert payload["truncated"] is False

    contains, _ = _call(vocabularies, "search_terms", term="diabetes hyperglycemia")
    assert [(r["code"], r["match"]) for r in contains["results"]] == [
        ("E11.65", "contains")
    ]


def test_search_limit_truncates_deterministically(vocabularies) -> None:
    first, _ = _call(vocabularies, "search_terms", term="diabetes", limit=2)
    second, _ = _call(vocabularies, "search_terms", term="diabetes", limit=2)

    assert first == second
    assert len(first["results"]) == 2
    assert first["truncated"] is True


def test_search_reaches_bundled_crosswalk_aliases(vocabularies) -> None:
    payload, _ = _call(vocabularies, "search_terms", term="发热")

    assert payload["results"] == [
        {
            "system": "chpo",
            "code": "CHPO:0001945",
            "display": "发热",
            "match": "exact",
            "maps_to": [{"system": "hpo", "code": "HP:0001945"}],
        }
    ]


def test_crosswalk_maps_through_bundled_cc0_tables(vocabularies) -> None:
    payload, is_error = _call(
        vocabularies, "crosswalk_code", source_system="ICD-10-CN", code="e11.900"
    )

    assert is_error is False
    assert payload["mappings"] == [
        {
            "target_system": "icd10",
            "target_code": "E11.9",
            "target_display": "Type 2 diabetes mellitus without complications",
            "crosswalk": "openmed-icd10cn-icd10-starter",
            "crosswalk_version": "2026.08.0",
        }
    ]
    filtered, _ = _call(
        vocabularies,
        "crosswalk_code",
        source_system="icd10cn",
        code="E11.900",
        target_system="hpo",
    )
    assert filtered["mappings"] == []


# --- errors ---------------------------------------------------------------


SENTINEL = "SENTINEL-not-a-code-7f3a"


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        (
            "lookup_code",
            {"system": "loinc", "code": "1234-5"},
            "vocabulary_unavailable",
        ),
        ("lookup_code", {"system": "synthetic", "code": "1"}, "unknown_system"),
        (
            "crosswalk_code",
            {"source_system": "icd10cm", "code": "E11"},
            "unknown_system",
        ),
        ("lookup_code", {"system": "icd10cm"}, "invalid_arguments"),
        (
            "lookup_code",
            {"system": "icd10cm", "code": "E11", SENTINEL: SENTINEL},
            "invalid_arguments",
        ),
        ("search_terms", {"term": "x", "limit": 500}, "invalid_arguments"),
        ("openmed_deidentify", {"text": SENTINEL}, "unknown_tool"),
    ],
)
def test_errors_are_structured_and_value_free(vocabularies, name, arguments, code):
    payload, is_error = call_med_codes_tool(vocabularies, name, arguments)

    assert is_error is True
    assert payload["error"]["code"] == code
    assert SENTINEL not in json.dumps(payload)


def test_handler_failures_become_internal_errors(vocabularies) -> None:
    registry = MedCodesToolRegistry()
    spec = MED_CODES_REGISTRY.get("list_vocabularies")

    def explode(vocabularies, arguments):
        raise RuntimeError(SENTINEL)

    registry.register(spec, explode)
    payload, is_error = call_med_codes_tool(
        vocabularies, "list_vocabularies", {}, registry=registry
    )

    assert is_error is True
    assert payload["error"]["code"] == "internal_error"
    assert SENTINEL not in json.dumps(payload)


# --- release formats ------------------------------------------------------


def test_cms_order_file_parses_codes_flags_and_parents(tmp_path: Path) -> None:
    release = tmp_path / "icd10cm_order_synthetic.txt"
    release.write_text(ICD10CM_ORDER, encoding="utf-8")

    table = load_code_table("icd10cm", release, version="synthetic")

    assert table.entries["A00"].billable is False
    assert table.entries["A00.0"].billable is True
    assert table.entries["A00.0"].display == "Cholera A"
    assert table.entries["A00.9"].parent_codes == ("A00",)
    assert table.children["A00"] == ("A00.0", "A00.1", "A00.9")
    assert table.describe()["version"] == "synthetic"


def test_hpo_obo_parses_a_multi_parent_hierarchy(tmp_path: Path) -> None:
    release = tmp_path / "hp.obo"
    release.write_text(HPO_OBO, encoding="utf-8")
    vocabularies = MedCodesVocabularies([load_code_table("hp", release)])

    lookup, _ = _call(vocabularies, "lookup_code", system="hpo", code="hp_0001945")
    ancestors, _ = _call(
        vocabularies, "code_ancestors", system="hpo", code="HP:0001945"
    )

    assert lookup["synonyms"] == ["Pyrexia", "Hyperthermia"]
    assert lookup["parent_codes"] == ["HP:0025142", "HP:0000118"]
    assert [item["code"] for item in ancestors["ancestors"]] == [
        "HP:0025142",
        "HP:0000118",
        "HP:0000001",
    ]
    assert "HP:0009999" not in vocabularies.table("hpo").entries


def test_rxnorm_rrf_keeps_only_unsuppressed_rxnorm_rows(tmp_path: Path) -> None:
    release = tmp_path / "RXNCONSO.RRF"
    release.write_text(RXNCONSO, encoding="utf-8")

    table = load_code_table("rxnorm", release)

    assert set(table.entries) == {"900001", "900002"}
    assert table.entries["900002"].display == "synthamine 10 MG Oral Tablet"
    assert table.entries["900002"].synonyms == ("synthamine 10mg tab",)


def test_release_column_names_are_recognized(tmp_path: Path) -> None:
    loinc = tmp_path / "Loinc.csv"
    loinc.write_text(
        '"LOINC_NUM","COMPONENT","LONG_COMMON_NAME"\n'
        '"99990-1","Synthetic analyte","Synthetic analyte [Mass/volume] in Serum"\n',
        encoding="utf-8",
    )
    jsonl = tmp_path / "mesh.jsonl"
    jsonl.write_text(
        json.dumps({"id": "D999990", "name": "Synthetic heading"}) + "\n",
        encoding="utf-8",
    )

    vocabularies = load_vocabularies([("loinc", loinc), ("mesh", jsonl)])

    assert vocabularies.table("loinc").entries["99990-1"].display == (
        "Synthetic analyte [Mass/volume] in Serum"
    )
    assert vocabularies.table("mesh").entries["D999990"].display == "Synthetic heading"


# --- MCP surface ----------------------------------------------------------


def _server(vocabularies: MedCodesVocabularies, **kwargs: Any):
    pytest.importorskip("mcp")
    from openmed.mcp.med_codes.server import create_med_codes_server

    return create_med_codes_server(vocabularies, **kwargs)


def test_server_lists_only_phi_free_tools(vocabularies) -> None:
    tools = asyncio.run(_server(vocabularies).list_tools())

    assert {tool.name for tool in tools} == TOOL_NAMES
    for tool in tools:
        spec = MED_CODES_REGISTRY.get(tool.name)
        assert tool.meta == {"openmed.life/data_class": PHI_FREE}
        assert tool.inputSchema == spec.input_schema
        assert tool.outputSchema == spec.output_schema
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.openWorldHint is False


def test_server_returns_structured_results(vocabularies) -> None:
    result = asyncio.run(
        _server(vocabularies).call_tool(
            "lookup_code", {"system": "icd10cm", "code": "I10"}
        )
    )

    assert result.isError is False
    assert result.structuredContent["display"] == "Essential (primary) hypertension"
    assert json.loads(result.content[0].text) == result.structuredContent


def test_client_session_round_trip(vocabularies) -> None:
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session

    server = _server(vocabularies)

    async def scenario() -> tuple[Any, Any, str]:
        async with create_connected_server_and_client_session(
            server._mcp_server
        ) as session:
            init = await session.initialize()
            listing = await session.list_tools()
            result = await session.call_tool(
                "code_ancestors", {"system": "icd10cm", "code": "E11.65"}
            )
            return listing, result, init.instructions or ""

    listing, result, instructions = asyncio.run(scenario())

    assert {tool.name for tool in listing.tools} == TOOL_NAMES
    assert result.isError is False
    assert [item["code"] for item in result.structuredContent["ancestors"]] == [
        "E11.6",
        "E11",
    ]
    assert "never send patient text" in instructions.casefold()


def test_default_server_serves_bundled_crosswalks_without_releases() -> None:
    pytest.importorskip("mcp")
    from openmed.mcp.med_codes.server import create_med_codes_server

    result = asyncio.run(create_med_codes_server().call_tool("list_vocabularies", {}))

    assert result.structuredContent["vocabularies"] == []
    assert len(result.structuredContent["crosswalks"]) == 3


# --- console entry point --------------------------------------------------


def test_console_script_is_declared() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert (
        pyproject["project"]["scripts"]["openmed-med-codes"]
        == "openmed.mcp.med_codes.server:main"
    )


def _record_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, int]]:
    fastmcp = pytest.importorskip("mcp.server.fastmcp").FastMCP
    started: list[tuple[str, str, int]] = []

    async def start_http(self):
        started.append(("streamable-http", self.settings.host, self.settings.port))

    async def start_stdio(self):
        started.append(("stdio", self.settings.host, self.settings.port))

    monkeypatch.setattr(fastmcp, "run_streamable_http_async", start_http)
    monkeypatch.setattr(fastmcp, "run_stdio_async", start_stdio)
    return started


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], ("stdio", "127.0.0.1", 8082)),
        (
            ["--transport", "http", "--host", "0.0.0.0", "--port", "9182"],
            ("streamable-http", "0.0.0.0", 9182),
        ),
    ],
)
def test_cli_runs_stdio_and_remote_http(monkeypatch, argv, expected) -> None:
    from openmed.mcp.med_codes.server import main

    started = _record_runs(monkeypatch)

    assert main([*argv, "--vocabulary", f"icd10cm={FIXTURE}"]) == 0
    assert started == [expected]


@pytest.mark.parametrize(
    "argv",
    [
        ["--vocabulary", "icd10cm"],
        ["--vocabulary", "snomed=/synthetic/release.csv"],
        ["--vocabulary", "icd10cm=/synthetic/missing.csv"],
        ["--port", "70000"],
    ],
)
def test_cli_refuses_bad_configuration(monkeypatch, capsys, argv) -> None:
    from openmed.mcp.med_codes.server import main

    started = _record_runs(monkeypatch)

    with pytest.raises(SystemExit) as raised:
        main(argv)

    assert raised.value.code == 2
    assert started == []
    assert "/synthetic/" not in capsys.readouterr().err


def test_cli_prints_the_version(capsys) -> None:
    from openmed import __version__
    from openmed.mcp.med_codes.server import main

    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == __version__


def test_package_exports_resolve_lazily() -> None:
    import openmed.mcp.med_codes as med_codes

    assert med_codes.MED_CODES_REGISTRY is MED_CODES_REGISTRY
    assert med_codes.load_vocabularies is load_vocabularies
    with pytest.raises(AttributeError):
        med_codes.openmed_deidentify  # noqa: B018
    assert "openmed.mcp.med_codes" in sys.modules


# --- PHI input refusals ---------------------------------------------------


@pytest.mark.parametrize(
    ("term", "categories"),
    [
        ("diabetes 123-45-6789", ["ssn"]),
        ("fever jane.doe@example.com", ["email"]),
        ("call 555-123-4567", ["phone_number"]),
        ("seen 01/02/1960", ["date"]),
        ("rash https://example.com/a", ["url"]),
    ],
)
def test_terms_with_structured_identifiers_are_refused(
    vocabularies, term, categories
) -> None:
    payload, is_error = _call(vocabularies, "search_terms", term=term)

    assert is_error is True
    assert payload["error"]["code"] == "phi_input_refused"
    assert payload["error"]["details"] == {
        "argument": "term",
        "reason": "structured_identifier",
        "categories": categories,
    }
    assert term not in json.dumps(payload)


@pytest.mark.parametrize(
    ("term", "reason"),
    [
        ("fever\nheadache", "multi_line"),
        ("pain\tknee", "multi_line"),
        ("MRN 4821937", "long_number"),
        ("chart 20240102", "long_number"),
    ],
)
def test_free_text_and_long_numbers_are_refused(vocabularies, term, reason) -> None:
    payload, is_error = _call(vocabularies, "search_terms", term=term)

    assert is_error is True
    assert payload["error"]["code"] == "phi_input_refused"
    assert payload["error"]["details"]["reason"] == reason


@pytest.fixture
def no_lookup(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import openmed.core.safety_sweep as safety_sweep_module

    called: list[str] = []

    def record(label: str):
        def _record(*args: Any, **kwargs: Any):
            called.append(label)
            raise AssertionError(label)

        return _record

    monkeypatch.setattr(MedCodesVocabularies, "search", record("search"))
    monkeypatch.setattr(safety_sweep_module, "safety_sweep", record("sweep"))
    return called


@pytest.mark.parametrize(
    ("term", "limit"),
    [
        ("diabetes " * 14, None),
        ("a b c d e f g h i j k l m", "words"),
    ],
)
def test_over_length_terms_are_refused_before_any_lookup(
    vocabularies, no_lookup, term, limit
) -> None:
    payload, is_error = _call(vocabularies, "search_terms", term=term)

    assert is_error is True
    assert payload["error"]["code"] == "input_too_long"
    if limit is not None:
        assert payload["error"]["details"]["limit"] == limit
    assert no_lookup == []


def test_check_term_caps_characters_for_direct_callers(no_lookup) -> None:
    from openmed.mcp.med_codes.errors import MedCodesToolError
    from openmed.mcp.med_codes.guard import MAX_TERM_CHARS, check_term

    with pytest.raises(MedCodesToolError) as raised:
        check_term("x" * (MAX_TERM_CHARS + 1))

    assert raised.value.code == "input_too_long"
    assert raised.value.details == {"argument": "term", "limit": "characters"}
    assert no_lookup == []


@pytest.mark.parametrize(
    "term",
    [
        "type 2 diabetes",
        "vitamin B12 deficiency",
        "COVID-19",
        "1,25-dihydroxyvitamin D",
        "stage 3 chronic kidney disease",
        "发热",
        "बुखार",
        "Type 2 diabetes mellitus with other specified complications",
    ],
)
def test_clinical_terms_pass_the_input_checks(vocabularies, term) -> None:
    payload, is_error = _call(vocabularies, "search_terms", term=term)

    assert is_error is False
    assert "results" in payload


@pytest.mark.parametrize(
    ("system", "code"),
    [
        ("icd10cm", "E11.9 jane"),
        ("icd10cm", "123456789"),
        ("icd10cm", "E1"),
        ("hpo", "0001945"),
        ("rxnorm", "123456789"),
        ("loinc", "jane"),
        ("mesh", "D12"),
        ("cvx", "1234"),
    ],
)
def test_codes_must_match_their_system_format(vocabularies, system, code) -> None:
    payload, is_error = _call(vocabularies, "lookup_code", system=system, code=code)

    assert is_error is True
    assert payload["error"]["code"] == "invalid_code_format"
    assert code not in json.dumps(payload)


@pytest.mark.parametrize(
    ("system", "code"),
    [
        ("hpo", "HP:0001945"),
        ("loinc", "2345-7"),
        ("loinc", "LP14635-4"),
        ("rxnorm", "860975"),
        ("mesh", "D003920"),
        ("cvx", "208"),
    ],
)
def test_well_formed_codes_reach_the_vocabulary_check(
    vocabularies, system, code
) -> None:
    payload, is_error = _call(vocabularies, "lookup_code", system=system, code=code)

    assert is_error is True
    assert payload["error"]["code"] == "vocabulary_unavailable"


def test_crosswalk_codes_are_format_checked(vocabularies) -> None:
    payload, is_error = _call(
        vocabularies, "crosswalk_code", source_system="chpo", code="HP:0001945"
    )

    assert is_error is True
    assert payload["error"]["code"] == "invalid_code_format"


def test_refusals_and_logs_never_contain_the_input(vocabularies, caplog) -> None:
    pytest.importorskip("mcp")
    import logging

    from mcp.shared.memory import create_connected_server_and_client_session

    from openmed.service.security import MCPLogFilter

    server = _server(vocabularies)
    calls = [
        ("search_terms", {"term": f"{SENTINEL} jane.doe@example.com"}),
        ("search_terms", {"term": f"{SENTINEL}\nline two"}),
        ("search_terms", {"term": f"{SENTINEL} " * 12}),
        ("lookup_code", {"system": "icd10cm", "code": SENTINEL}),
        (SENTINEL, {"term": SENTINEL}),
    ]

    async def scenario() -> list[Any]:
        async with create_connected_server_and_client_session(
            server._mcp_server
        ) as session:
            await session.initialize()
            return [await session.call_tool(name, args) for name, args in calls]

    with caplog.at_level(logging.DEBUG):
        results = asyncio.run(scenario())

    codes = [result.structuredContent["error"]["code"] for result in results]
    assert codes == [
        "phi_input_refused",
        "phi_input_refused",
        "input_too_long",
        "invalid_code_format",
        "unknown_tool",
    ]
    for result in results:
        assert result.isError is True
        assert SENTINEL not in result.model_dump_json()
    assert SENTINEL not in caplog.text
    assert "tool=search_terms code=phi_input_refused" in caplog.text
    assert "tool=unregistered code=unknown_tool" in caplog.text
    for name in ("openmed.mcp", "mcp"):
        assert any(
            isinstance(item, MCPLogFilter) for item in logging.getLogger(name).filters
        )
