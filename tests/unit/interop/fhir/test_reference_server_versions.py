"""Offline tests for reference-server version binding and report escaping."""

from __future__ import annotations

import httpx
import pytest

from openmed.interop.fhir.conformance import (
    CASES,
    ConformanceResult,
    Outcome,
    ReferenceProfile,
    classify,
    escape_reference_version,
    run_reference_server,
)
from openmed.interop.fhir_capability_preflight import (
    CapabilityStatementError,
    FHIRPreflightReason,
    FHIRPreflightStatus,
    FHIRWriteInteraction,
    FHIRWritePlan,
    parse_capability_statement,
    preflight_write_plan,
)
from tests.fixtures.fhir_capabilities import build_capability_statement

_BASE_URL = "http://localhost:8888/fhir"
_EDGE_VERSION = "edge:e23f1d9689"


@pytest.mark.parametrize(
    ("version", "reported"),
    [
        (_EDGE_VERSION, "edge%3Ae23f1d9689"),
        ("2611", "2611"),
        ("2611.1", "2611.1"),
        ("9.0.0", "9.0.0"),
        ("5.2.19-0a67b01", "5.2.19-0a67b01"),
        ("1.0.0+build.5", "1.0.0%2Bbuild.5"),
        ("2.0 beta", "2.0%20beta"),
        ("100%", "100%25"),
        ("1.0-é", "1.0-%C3%A9"),
        ("a/../b\\c", "a%2F..%2Fb%5Cc"),
        ("v|`x`<b>@#~*", "v%7C%60x%60%3Cb%3E%40%23%7E%2A"),
    ],
)
def test_any_printable_fhir_version_is_accepted_and_escaped(
    version: str, reported: str
) -> None:
    profile = ReferenceProfile("aidbox", version, _BASE_URL)

    # The raw value is kept for the exact CapabilityStatement comparison.
    assert profile.version == version
    assert profile.report_version == reported
    assert escape_reference_version(version) == reported
    result = classify(profile, "etag_conflict", supported=True, passed=True)
    assert result.version == reported
    assert result.to_dict()["version"] == reported
    assert repr(profile) == f"ReferenceProfile(server='aidbox', version={reported!r})"


def test_report_form_is_deterministic_and_injective() -> None:
    versions = ["edge:1", "edge%3A1", "edge 1", "edge+1", "edge_1", "edge-1"]
    reported = [escape_reference_version(version) for version in versions]

    assert reported == [escape_reference_version(version) for version in versions]
    assert len(set(reported)) == len(versions)
    assert reported[:2] == ["edge%3A1", "edge%253A1"]


@pytest.mark.parametrize(
    "version",
    [
        "",
        "   ",
        "1.0\n",
        "1.0\r\nX-Injected: 1",
        "1.0\t",
        "\x00",
        "\x1b[31m1.0",
        "1.0\x7f",
        "1.0\u2028",
        "1.0\u202e",
        "1.0\u200b",
        "1.0\xa0",
        "\ud800",
        "a" * 65,
        "é" * 33,
        None,
        1.0,
    ],
    ids=[
        "empty",
        "blank",
        "newline",
        "header-injection",
        "tab",
        "nul",
        "ansi-escape",
        "delete",
        "line-separator",
        "bidi-override",
        "zero-width-space",
        "no-break-space",
        "lone-surrogate",
        "overlong-ascii",
        "overlong-utf8",
        "none",
        "number",
    ],
)
def test_hostile_versions_are_rejected_without_echo(version: object) -> None:
    with pytest.raises(ValueError, match="invalid reference server version") as error:
        ReferenceProfile("aidbox", version, _BASE_URL)  # type: ignore[arg-type]
    if isinstance(version, str) and version.strip():
        assert version not in str(error.value)
    with pytest.raises(ValueError, match="invalid reference server version"):
        escape_reference_version(version)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "version",
    [
        _EDGE_VERSION,
        "2.0 beta",
        "%41",
        "%0A",
        "%ZZ",
        "%c3%a9",
        "%FF",
        "%20",
        "%25" * 65,
        "",
    ],
)
def test_result_accepts_only_the_canonical_report_form(version: str) -> None:
    with pytest.raises(ValueError, match="invalid conformance result"):
        ConformanceResult("aidbox", version, "etag_conflict", Outcome.PASS, "observed")


def test_result_accepts_escaped_edge_version() -> None:
    result = ConformanceResult(
        "aidbox", "edge%3Ae23f1d9689", "etag_conflict", Outcome.PASS, "observed"
    )

    assert result.to_dict()["version"] == "edge%3Ae23f1d9689"


def _statement(version: str | None, *, native_types: bool = False) -> dict:
    statement = build_capability_statement(
        resource_type="Patient", resource_interactions=("read", "search-type")
    )
    if version is not None:
        statement["software"] = {"name": "Aidbox", "version": version}
    if native_types:
        # Without compliant mode Aidbox lists internal types beside FHIR ones.
        statement["rest"][0]["resource"].extend(
            {"type": name, "interaction": [{"code": "read"}]}
            for name in ("ui_history", "ui_snippet")
        )
    return statement


def _run(statement: dict) -> tuple[tuple[ConformanceResult, ...], list[str]]:
    requests: list[str] = []

    def transport(request: httpx.Request) -> httpx.Response:
        requests.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=statement)
        return httpx.Response(404)

    profile = ReferenceProfile("aidbox", _EDGE_VERSION, _BASE_URL)
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        return run_reference_server(profile, client), requests


def test_edge_version_binds_and_reports_only_the_escaped_form() -> None:
    results, requests = _run(_statement(_EDGE_VERSION))

    # A read-only Patient declaration disables the write probes, so the run
    # stops after metadata without a single write.
    assert requests == ["GET /fhir/metadata"]
    assert [item.case for item in results] == list(CASES)
    assert {item.outcome for item in results} == {Outcome.UNSUPPORTED}
    assert {item.version for item in results} == {"edge%3Ae23f1d9689"}
    serialized = str([item.to_dict() for item in results])
    assert _EDGE_VERSION not in serialized
    assert "localhost" not in serialized


@pytest.mark.parametrize(
    "reported",
    [None, "edge:0000000000", "2611"],
    ids=["unreported", "other-build", "other-release"],
)
def test_absent_or_different_software_version_fails_closed(
    reported: str | None,
) -> None:
    results, requests = _run(_statement(reported))

    assert requests == ["GET /fhir/metadata"]
    assert [item.case for item in results] == list(CASES)
    assert {item.outcome for item in results} == {Outcome.FAIL}
    assert {item.reason_code for item in results} == {"unexpected_response"}


def test_native_capability_statement_without_compliant_mode_fails_closed() -> None:
    native = _statement(_EDGE_VERSION, native_types=True)

    with pytest.raises(CapabilityStatementError) as error:
        parse_capability_statement(native)
    assert error.value.reason_code is FHIRPreflightReason.CAPABILITY_STATEMENT_MALFORMED
    assert "ui_history" not in str(error.value)
    preflight = preflight_write_plan(
        native, FHIRWritePlan(FHIRWriteInteraction.CREATE, "Patient")
    )
    assert preflight.status is FHIRPreflightStatus.REVIEW

    results, requests = _run(native)

    assert requests == ["GET /fhir/metadata"]
    assert {item.outcome for item in results} == {Outcome.FAIL}
    assert "ui_history" not in str([item.to_dict() for item in results])
