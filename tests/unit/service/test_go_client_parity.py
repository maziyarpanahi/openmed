"""Drift and packaging checks for the generated Go REST client.

The client in ``clients/go/client_gen.go`` is rendered from
``docs/api/openapi.json`` by ``scripts/generate_rest_clients.py``. Its parity
with the service is the committed file being exactly what the generator
renders, so these tests render the client in memory and diff it against the
committed file instead of matching names with regular expressions. The
``go-rest-client`` CI job runs the same check plus ``gofmt``, ``go vet`` and
``go test``.
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import pytest
import yaml

from scripts import generate_rest_clients as generator

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "docs/api/openapi.json"
SDK_ROOT = ROOT / "clients/go"
SDK_SOURCE_PATH = SDK_ROOT / "client_gen.go"
SDK_TRANSPORT_PATH = SDK_ROOT / "transport.go"
SDK_README_PATH = SDK_ROOT / "README.md"
SDK_GOMOD_PATH = SDK_ROOT / "go.mod"
CI_WORKFLOW_PATH = ROOT / ".github/workflows/ci.yml"
GENERATED_RELPATH = "clients/go/client_gen.go"
FULL_SHA = re.compile(r"^actions/setup-go@[0-9a-f]{40}$")


def _document() -> dict:
    return json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))


def _drift_report(rendered: str, committed: str) -> str:
    """Return a short unified diff naming the generated file, or ``""``."""
    if rendered == committed:
        return ""
    diff = difflib.unified_diff(
        committed.splitlines(keepends=True),
        rendered.splitlines(keepends=True),
        fromfile=f"{GENERATED_RELPATH} (committed)",
        tofile=f"{GENERATED_RELPATH} (rendered from docs/api/openapi.json)",
        n=1,
    )
    lines = list(diff)
    shown = "".join(lines[:40])
    more = f"... {len(lines) - 40} more diff lines\n" if len(lines) > 40 else ""
    return (
        f"{GENERATED_RELPATH} is stale; run "
        "`python scripts/generate_rest_clients.py --target go`.\n" + shown + more
    )


@pytest.fixture
def scratch_client(tmp_path, monkeypatch) -> Path:
    """Point the generator at a scratch copy of the committed client."""
    output = tmp_path / GENERATED_RELPATH
    output.parent.mkdir(parents=True)
    output.write_text(SDK_SOURCE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setitem(generator.TARGETS, "go", (output, generator.render_go))
    return output


def _changed_openapi(tmp_path: Path) -> tuple[dict, Path]:
    document = _document()
    document["paths"]["/livez"]["get"]["operationId"] = "synthetic_probe_livez_get"
    changed = tmp_path / "openapi.json"
    changed.write_text(json.dumps(document), encoding="utf-8")
    return document, changed


def test_committed_go_client_matches_the_rendered_client() -> None:
    rendered = generator.render_go(_document())
    committed = SDK_SOURCE_PATH.read_text(encoding="utf-8")

    report = _drift_report(rendered, committed)

    assert not report, report


def test_hand_edited_client_fails_the_diff_with_the_file_name(
    scratch_client, capsys
) -> None:
    committed = scratch_client.read_text(encoding="utf-8")
    edited = committed.replace(
        "func (c *Client) PIIDeidentify(", "func (c *Client) PIIDeidentifyNow(", 1
    )
    assert edited != committed
    scratch_client.write_text(edited, encoding="utf-8")

    report = _drift_report(generator.render_go(_document()), edited)
    assert report.startswith(f"{GENERATED_RELPATH} is stale")
    assert "PIIDeidentifyNow" in report

    assert generator.main(["--check", "--target", "go"]) == 1
    assert GENERATED_RELPATH in capsys.readouterr().err


def test_openapi_change_without_regeneration_fails_the_diff(
    scratch_client, tmp_path, capsys
) -> None:
    document, changed = _changed_openapi(tmp_path)

    report = _drift_report(
        generator.render_go(document), scratch_client.read_text(encoding="utf-8")
    )
    assert report.startswith(f"{GENERATED_RELPATH} is stale")
    assert "SyntheticProbe" in report

    assert generator.main(["--check", "--target", "go", "--openapi", str(changed)]) == 1
    error = capsys.readouterr().err
    assert GENERATED_RELPATH in error
    assert "synthetic_probe" not in error
    assert "SyntheticProbe" not in error


def test_regenerating_after_an_openapi_change_clears_the_drift(
    scratch_client, tmp_path
) -> None:
    document, changed = _changed_openapi(tmp_path)

    assert generator.main(["--target", "go", "--openapi", str(changed)]) == 0
    assert generator.main(["--check", "--target", "go", "--openapi", str(changed)]) == 0
    assert not _drift_report(
        generator.render_go(document), scratch_client.read_text(encoding="utf-8")
    )


def test_go_generate_directive_runs_the_generator() -> None:
    transport = SDK_TRANSPORT_PATH.read_text(encoding="utf-8")

    assert (
        "//go:generate python3 ../../scripts/generate_rest_clients.py --target go\n"
        in transport
    )
    assert SDK_SOURCE_PATH.read_text(encoding="utf-8").startswith(
        "// Code generated from docs/api/openapi.json"
    )


def test_go_drift_check_runs_in_ci_for_every_pull_request() -> None:
    ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    job = ci["jobs"]["go-rest-client"]
    steps = job["steps"]
    runs = [step.get("run", "") for step in steps]
    setup = next(step for step in steps if "setup-go" in step.get("uses", ""))

    assert FULL_SHA.match(setup["uses"]), setup["uses"]
    assert setup["with"]["go-version"] == "1.22"
    assert job["env"]["GOTOOLCHAIN"] == "local"
    assert job["defaults"]["run"]["working-directory"] == "clients/go"
    check = next(
        i
        for i, run in enumerate(runs)
        if "scripts/generate_rest_clients.py --check --target go" in run
    )
    assert steps[check]["working-directory"] == "."
    gofmt = next(i for i, run in enumerate(runs) if "gofmt -l ." in run)
    tests = next(i for i, run in enumerate(runs) if "go test ./..." in run)
    assert "go vet ./..." in runs[tests]
    assert check < gofmt < tests
    # The job must run for every pull request, so a change to clients/go or to
    # docs/api/openapi.json can never skip it.
    assert "if" not in job
    assert "paths" not in ci[True]["pull_request"]


def test_go_pii_languages_match_core_and_openapi() -> None:
    from openmed.core.pii_i18n import (
        INDIC_NER_LANGUAGES,
        SUPPORTED_LANGUAGES,
        USER_SUPPLIED_MODEL_LANGUAGES,
    )

    registered = (
        SUPPORTED_LANGUAGES | INDIC_NER_LANGUAGES | USER_SUPPLIED_MODEL_LANGUAGES
    )
    source = SDK_SOURCE_PATH.read_text(encoding="utf-8")
    go_languages = set(
        re.findall(
            r'^\tPIILanguage[A-Z][a-z] +PIILanguage = "([a-z]{2})"$',
            source,
            flags=re.MULTILINE,
        )
    )
    openapi_language_sets = {
        frozenset(properties["lang"]["enum"])
        for schema in _document()["components"]["schemas"].values()
        for properties in [schema.get("properties", {})]
        if isinstance(properties.get("lang"), dict) and "enum" in properties["lang"]
    }

    assert go_languages == registered
    assert openapi_language_sets == {frozenset(registered)}


def test_go_module_is_versioned_and_has_no_external_dependencies() -> None:
    gomod = SDK_GOMOD_PATH.read_text(encoding="utf-8")

    assert re.search(
        r"^module github\.com/maziyarpanahi/openmed/clients/go/v5$", gomod, re.M
    )
    assert re.search(r"^go 1\.22$", gomod, re.MULTILINE)
    assert "require" not in gomod, "The Go client must not declare dependencies."
    assert not (SDK_ROOT / "go.sum").exists(), (
        "A go.sum indicates external dependencies were added."
    )
    assert "openmed/clients/go/v5" in SDK_README_PATH.read_text(encoding="utf-8")


def test_go_client_error_type_is_implemented_and_documented() -> None:
    generated = SDK_SOURCE_PATH.read_text(encoding="utf-8")
    transport = SDK_TRANSPORT_PATH.read_text(encoding="utf-8")
    readme = SDK_README_PATH.read_text(encoding="utf-8")
    operations = generator.collect_operations(_document())

    assert "type APIError struct" in transport
    assert "func (e *APIError) Error() string" in transport
    assert "type ErrorEnvelope struct" in transport
    assert "func AsAPIError(err error) (*APIError, bool)" in transport
    # Every generated method takes a context for cancellation and deadlines.
    methods = re.findall(r"^func \(c \*Client\) \w+\(", generated, re.MULTILINE)
    with_context = re.findall(
        r"^func \(c \*Client\) \w+\(\n?\t?ctx context\.Context[,)]",
        generated,
        re.MULTILINE,
    )
    assert len(methods) == len(with_context) == len(operations)

    for term in ("APIError", "AsAPIError", "error.code", "error.message"):
        assert term in readme
    assert "error.details" in readme
