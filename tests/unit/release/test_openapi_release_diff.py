"""Tests for the REST OpenAPI comparison against the latest 4.3 release tag."""

from __future__ import annotations

import builtins
import copy
import json
import os
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.release import openapi_release_diff as diff_tool
from scripts.release.check_removals_ledger import _migration_anchor_issue

ROOT = Path(__file__).resolve().parents[3]
DOCUMENT = "docs/api/openapi.json"
GUIDE_LINK = "docs/migration/4.3-to-5.0.md#rest-api-changes"

GIT_ENV = {
    "GIT_AUTHOR_NAME": "Test Maintainer",
    "GIT_AUTHOR_EMAIL": "maintainer@example.org",
    "GIT_COMMITTER_NAME": "Test Maintainer",
    "GIT_COMMITTER_EMAIL": "maintainer@example.org",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}

# Synthetic document values that must never reach a report.
EXAMPLE = "SENTINEL-EXAMPLE-7f3a"
DEFAULT = "SENTINEL-DEFAULT-91c2"
ENUM = "SENTINEL-ENUM-44d0"
DESCRIPTION = "SENTINEL-DESCRIPTION-0b1e"
SENTINELS = (EXAMPLE, DEFAULT, ENUM, DESCRIPTION)

OP = "/paths/~1notes/post"
REQ = OP + "/requestBody/content/application~1json/schema"
RESP = OP + "/responses/200/content/application~1json/schema"
LIST = "/paths/~1notes/get/responses/200/content/application~1json/schema/items"


def _base() -> dict[str, Any]:
    note_ref = {"$ref": "#/components/schemas/NoteResponse"}
    return {
        "openapi": "3.1.0",
        "info": {"title": "Synthetic contract", "version": "4.3.0"},
        "paths": {
            "/notes": {
                "post": {
                    "description": DESCRIPTION,
                    "parameters": [
                        {
                            "name": "mode",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string", "enum": ["fast", "full"]},
                        },
                        {
                            "name": "X-Trace",
                            "in": "header",
                            "required": False,
                            "schema": {"type": "string"},
                            "example": EXAMPLE,
                        },
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/NoteRequest"},
                                "examples": {"note": {"value": {"text": EXAMPLE}}},
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Created",
                            "content": {"application/json": {"schema": note_ref}},
                        },
                        "422": {
                            "description": "Invalid",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Problem"}
                                }
                            },
                        },
                    },
                },
                "get": {
                    "responses": {
                        "200": {
                            "description": "Listed",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": note_ref}
                                }
                            },
                        }
                    }
                },
            },
            "/notes/{note_id}": {
                "parameters": [
                    {
                        "name": "note_id",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                    }
                ],
                "delete": {"responses": {"204": {"description": "Deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "NoteRequest": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {
                            "type": "string",
                            "maxLength": 1000,
                            "examples": [EXAMPLE],
                        },
                        "language": {"type": "string", "default": DEFAULT},
                        "shift_dates": {
                            "anyOf": [{"type": "boolean"}, {"type": "null"}]
                        },
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "count": {"type": "integer", "minimum": 0},
                    },
                },
                "NoteResponse": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string", "example": EXAMPLE},
                        "status": {"type": "string", "enum": ["ok", ENUM]},
                        "evidence": {
                            "anyOf": [
                                {"$ref": "#/components/schemas/Evidence"},
                                {"type": "null"},
                            ]
                        },
                        "children": {"type": "array", "items": note_ref},
                    },
                },
                "Evidence": {
                    "type": "object",
                    "properties": {
                        "rule": {"type": "string"},
                        "score": {"type": "number"},
                    },
                },
                "Problem": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "detail": {"type": "string"},
                    },
                },
            }
        },
        "x-openmed-experimental-paths": {
            "/experimental/preview": {
                "post": {"responses": {"200": {"description": "Experimental"}}}
            }
        },
    }


def _schemas(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["components"]["schemas"]


def _post(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["paths"]["/notes"]["post"]


def _params(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return _post(doc)["parameters"]


def _set(target: dict[str, Any], key: str, value: Any) -> None:
    target[key] = value


def _rename_media(container: dict[str, Any], old: str, new: str) -> None:
    container[new] = container.pop(old)


def _drop_required_text(doc: dict[str, Any]) -> None:
    _schemas(doc)["NoteRequest"]["required"] = []


def _rename_evidence(doc: dict[str, Any]) -> None:
    schemas = _schemas(doc)
    schemas["EvidenceRef"] = schemas.pop("Evidence")
    schemas["NoteResponse"]["properties"]["evidence"]["anyOf"][0] = {
        "$ref": "#/components/schemas/EvidenceRef"
    }


def _inline_request(doc: dict[str, Any]) -> None:
    content = _post(doc)["requestBody"]["content"]["application/json"]
    content["schema"] = copy.deepcopy(_schemas(doc)["NoteRequest"])


def _wrap_request_in_all_of(doc: dict[str, Any]) -> None:
    content = _post(doc)["requestBody"]["content"]["application/json"]
    content["schema"] = {"allOf": [{"$ref": "#/components/schemas/NoteRequest"}]}


def _add_paths(doc: dict[str, Any]) -> None:
    doc["paths"]["/summaries"] = {"post": {"responses": {"200": {"description": "x"}}}}
    doc["paths"]["/notes"]["put"] = {"responses": {"200": {"description": "x"}}}


def _change_text(doc: dict[str, Any]) -> None:
    _post(doc)["description"] = "Changed " + DESCRIPTION
    _schemas(doc)["NoteRequest"]["properties"]["language"]["default"] = "x"
    _schemas(doc)["NoteResponse"]["properties"]["id"]["example"] = "y"


def _nested_change_in_recursive_schema(doc: dict[str, Any]) -> None:
    del _schemas(doc)["Evidence"]["properties"]["score"]


BREAKING_CASES: list[Any] = [
    pytest.param(
        lambda doc: doc["paths"].pop("/notes/{note_id}"),
        [
            (
                "path_removed",
                "DELETE /notes/{note_id}",
                "/paths/~1notes~1{note_id}/delete",
            )
        ],
        id="path-removed",
    ),
    pytest.param(
        lambda doc: doc["paths"]["/notes"].pop("get"),
        [("operation_removed", "GET /notes", "/paths/~1notes/get")],
        id="operation-removed",
    ),
    pytest.param(
        lambda doc: _schemas(doc)["NoteRequest"]["properties"].pop("shift_dates"),
        [("request_field_removed", "POST /notes", REQ + "/properties/shift_dates")],
        id="request-field-removed",
    ),
    pytest.param(
        lambda doc: _schemas(doc)["NoteRequest"]["required"].append("language"),
        [("request_field_required", "POST /notes", REQ + "/properties/language")],
        id="request-field-now-required",
    ),
    pytest.param(
        lambda doc: (
            _schemas(doc)["NoteRequest"]["properties"].update(
                consent={"type": "boolean"}
            ),
            _schemas(doc)["NoteRequest"]["required"].append("consent"),
        ),
        [("request_field_required", "POST /notes", REQ + "/properties/consent")],
        id="request-field-added-as-required",
    ),
    pytest.param(
        lambda doc: _params(doc).pop(0),
        [("request_parameter_removed", "POST /notes", OP + "/parameters/query/mode")],
        id="request-parameter-removed",
    ),
    pytest.param(
        lambda doc: _set(_params(doc)[1], "required", True),
        [
            (
                "request_parameter_required",
                "POST /notes",
                OP + "/parameters/header/x-trace",
            )
        ],
        id="request-parameter-now-required",
    ),
    pytest.param(
        lambda doc: _params(doc).append(
            {"name": "tenant", "in": "query", "required": True, "schema": {}}
        ),
        [
            (
                "request_parameter_required",
                "POST /notes",
                OP + "/parameters/query/tenant",
            )
        ],
        id="request-parameter-added-as-required",
    ),
    pytest.param(
        lambda doc: _post(doc).pop("requestBody"),
        [("request_body_removed", "POST /notes", OP + "/requestBody")],
        id="request-body-removed",
    ),
    pytest.param(
        lambda doc: _set(
            doc["paths"]["/notes"]["get"],
            "requestBody",
            {"required": True, "content": {"application/json": {"schema": {}}}},
        ),
        [("request_body_required", "GET /notes", "/paths/~1notes/get/requestBody")],
        id="request-body-now-required",
    ),
    pytest.param(
        lambda doc: _rename_media(
            _post(doc)["requestBody"]["content"],
            "application/json",
            "application/x-ndjson",
        ),
        [
            (
                "request_media_type_removed",
                "POST /notes",
                OP + "/requestBody/content/application~1json",
            )
        ],
        id="request-media-type-removed",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteRequest"]["properties"],
            "shift_dates",
            {"type": "boolean"},
        ),
        [("type_narrowed", "POST /notes", REQ + "/properties/shift_dates")],
        id="request-type-narrowed",
    ),
    pytest.param(
        lambda doc: _set(_params(doc)[0]["schema"], "enum", ["fast"]),
        [("enum_narrowed", "POST /notes", OP + "/parameters/query/mode/schema")],
        id="request-enum-value-removed",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteRequest"]["properties"]["language"], "enum", ["en"]
        ),
        [("enum_narrowed", "POST /notes", REQ + "/properties/language")],
        id="request-free-value-becomes-enum",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteRequest"]["properties"]["text"], "maxLength", 500
        ),
        [("constraint_narrowed", "POST /notes", REQ + "/properties/text")],
        id="request-max-length-lowered",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteRequest"]["properties"]["count"], "maximum", 16
        ),
        [("constraint_narrowed", "POST /notes", REQ + "/properties/count")],
        id="request-maximum-added",
    ),
    pytest.param(
        lambda doc: _set(_schemas(doc)["NoteRequest"], "additionalProperties", False),
        [
            (
                "additional_properties_closed",
                "POST /notes",
                REQ + "/additionalProperties",
            )
        ],
        id="request-additional-properties-closed",
    ),
    pytest.param(
        lambda doc: _rename_media(_post(doc)["responses"], "200", "201"),
        [("response_removed", "POST /notes", OP + "/responses/200")],
        id="success-response-removed",
    ),
    pytest.param(
        lambda doc: _rename_media(
            _post(doc)["responses"]["200"]["content"], "application/json", "text/plain"
        ),
        [
            (
                "response_media_type_removed",
                "POST /notes",
                OP + "/responses/200/content/application~1json",
            )
        ],
        id="response-media-type-removed",
    ),
    pytest.param(
        lambda doc: _schemas(doc)["Evidence"]["properties"].pop("rule"),
        [
            (
                "response_field_removed",
                "GET /notes",
                LIST + "/properties/evidence/properties/rule",
            ),
            (
                "response_field_removed",
                "POST /notes",
                RESP + "/properties/evidence/properties/rule",
            ),
        ],
        id="shared-response-field-removed-in-every-operation",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteResponse"]["properties"],
            "evidence",
            {"type": "array", "items": {"$ref": "#/components/schemas/Evidence"}},
        ),
        [
            ("type_changed", "GET /notes", LIST + "/properties/evidence"),
            ("type_changed", "POST /notes", RESP + "/properties/evidence"),
        ],
        id="response-object-becomes-list",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteResponse"]["properties"]["id"],
            "type",
            ["string", "null"],
        ),
        [
            ("type_changed", "GET /notes", LIST + "/properties/id"),
            ("type_changed", "POST /notes", RESP + "/properties/id"),
        ],
        id="response-value-becomes-nullable",
    ),
    pytest.param(
        lambda doc: _schemas(doc)["Problem"]["properties"].pop("code"),
        [
            (
                "response_field_removed",
                "POST /notes",
                OP + "/responses/422/content/application~1json/schema/properties/code",
            )
        ],
        id="error-response-field-removed",
    ),
    pytest.param(
        _nested_change_in_recursive_schema,
        [
            (
                "response_field_removed",
                "GET /notes",
                LIST + "/properties/evidence/properties/score",
            ),
            (
                "response_field_removed",
                "POST /notes",
                RESP + "/properties/evidence/properties/score",
            ),
        ],
        id="recursive-schema-terminates",
    ),
]

COMPATIBLE_CASES: list[Any] = [
    pytest.param(
        lambda doc: _schemas(doc)["NoteRequest"]["properties"].update(
            note_type={"type": "string"}
        ),
        id="optional-request-field-added",
    ),
    pytest.param(
        lambda doc: _schemas(doc)["NoteResponse"]["properties"].update(
            receipt={"type": "object"}
        ),
        id="response-field-added",
    ),
    pytest.param(_add_paths, id="operations-added"),
    pytest.param(
        lambda doc: _set(_params(doc)[0]["schema"], "enum", ["fast", "full", "lite"]),
        id="request-enum-widened",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteRequest"]["properties"]["text"], "maxLength", 2000
        ),
        id="request-constraint-relaxed",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteRequest"]["properties"]["count"], "type", "number"
        ),
        id="request-type-widened",
    ),
    pytest.param(_drop_required_text, id="request-field-made-optional"),
    pytest.param(
        lambda doc: _set(_post(doc)["requestBody"], "required", False),
        id="request-body-made-optional",
    ),
    pytest.param(
        lambda doc: _post(doc)["responses"].pop("422"), id="error-response-removed"
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteResponse"]["properties"]["status"], "enum", ["ok"]
        ),
        id="response-enum-value-removed",
    ),
    pytest.param(
        lambda doc: _set(
            _schemas(doc)["NoteResponse"]["properties"]["status"],
            "enum",
            ["ok", ENUM, "queued"],
        ),
        id="response-enum-value-added",
    ),
    pytest.param(_rename_evidence, id="component-renamed"),
    pytest.param(_inline_request, id="request-schema-inlined"),
    pytest.param(_wrap_request_in_all_of, id="request-schema-wrapped-in-all-of"),
    pytest.param(
        lambda doc: _set(_params(doc)[1], "name", "x-trace"),
        id="header-name-case-changed",
    ),
    pytest.param(
        lambda doc: doc.pop("x-openmed-experimental-paths"),
        id="experimental-path-removed",
    ),
    pytest.param(_change_text, id="descriptions-examples-defaults-changed"),
]


def _triples(diff: diff_tool.OpenApiReleaseDiff) -> list[tuple[str, str, str]]:
    return [(item.code, item.operation, item.pointer) for item in diff.breaks]


@pytest.mark.parametrize(("mutate", "expected"), BREAKING_CASES)
def test_breaks_are_classified_with_operation_and_pointer(
    mutate: Callable[[dict[str, Any]], Any], expected: list[tuple[str, str, str]]
) -> None:
    head = _base()
    mutate(head)

    diff = diff_tool.diff_documents(_base(), head)

    assert sorted(_triples(diff), key=lambda item: (item[1], item[2])) == expected
    assert {item.code for item in diff.breaks} <= set(diff_tool.BREAK_CODES)
    assert not diff.passed


@pytest.mark.parametrize("mutate", COMPATIBLE_CASES)
def test_compatible_changes_are_not_breaks(
    mutate: Callable[[dict[str, Any]], Any],
) -> None:
    head = _base()
    mutate(head)

    diff = diff_tool.diff_documents(_base(), head)

    assert _triples(diff) == []
    assert diff.passed


def test_identical_documents_have_no_breaks() -> None:
    diff = diff_tool.diff_documents(_base(), _base())

    assert diff.breaks == ()
    assert (diff.base_operations, diff.head_operations) == (3, 3)


def test_committed_document_compares_cleanly_with_itself() -> None:
    document = json.loads((ROOT / DOCUMENT).read_text(encoding="utf-8"))

    diff = diff_tool.diff_documents(document, copy.deepcopy(document))

    assert diff.breaks == ()
    assert diff.base_operations == len(
        [
            method
            for item in document["paths"].values()
            for method in item
            if method in diff_tool.HTTP_METHODS
        ]
    )


def _entry(**overrides: Any) -> dict[str, Any]:
    entry = {
        "id": "notes-shift-dates-removed",
        "operation": "POST /notes",
        "pointer": REQ + "/properties/shift_dates",
        "issue": 5170,
        "migration_anchor": GUIDE_LINK,
    }
    entry.update(overrides)
    return entry


def _allowlist_file(tmp_path: Path, *entries: dict[str, Any]) -> Path:
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps({"breaks": list(entries)}), encoding="utf-8")
    return path


def test_allowlist_entry_accepts_only_its_own_break(tmp_path: Path) -> None:
    head = _base()
    _schemas(head)["NoteRequest"]["properties"].pop("shift_dates")
    _schemas(head)["NoteRequest"]["properties"].pop("tags")
    entries = diff_tool.load_allowlist(_allowlist_file(tmp_path, _entry()))

    diff = diff_tool.diff_documents(_base(), head, allowlist=entries)

    assert [item.allowed_by for item in diff.breaks] == [
        "notes-shift-dates-removed",
        None,
    ]
    assert [item.pointer for item in diff.failing] == [REQ + "/properties/tags"]
    assert diff.stale_allowlist == ()
    assert not diff.passed


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **GIT_ENV},
    )
    return result.stdout


def _write_document(repo: Path, payload: dict[str, Any]) -> None:
    path = repo / DOCUMENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _commit(repo: Path, message: str, *, tags: tuple[str, ...] = ()) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    for tag in tags:
        _git(repo, "tag", tag)


@pytest.fixture
def release_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _write_document(repo, _base())
    _commit(repo, "release 4.3", tags=("v4.3.0",))
    return repo


def _main(repo: Path, allowlist: Path, *extra: str) -> int:
    return diff_tool.main(
        ["--repo-root", str(repo), "--allowlist", str(allowlist), *extra]
    )


def _drop_evidence_rule(repo: Path) -> None:
    head = _base()
    _schemas(head)["Evidence"]["properties"].pop("rule")
    _write_document(repo, head)


def test_removed_field_fails_and_the_same_pair_passes_with_an_allowlist_entry(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _drop_evidence_rule(release_repo)
    report = tmp_path / "report.json"

    failed = _main(release_repo, _allowlist_file(tmp_path), "--json", str(report))

    assert failed == 1
    payload = json.loads(report.read_text())
    assert payload["status"] == "failed"
    assert payload["base_ref"] == "v4.3.0"
    assert payload["summary"]["failing"] == 2
    captured = capsys.readouterr()
    assert (
        "response_field_removed: POST /notes "
        + RESP
        + "/properties/evidence/properties/rule"
    ) in captured.out
    assert "openapi_break_allowlist.json" in captured.err

    allowlist = _allowlist_file(
        tmp_path,
        _entry(
            id="evidence-rule-list",
            operation="GET /notes",
            pointer=LIST + "/properties/evidence/properties/rule",
        ),
        _entry(
            id="evidence-rule-create",
            pointer=RESP + "/properties/evidence/properties/rule",
        ),
    )

    assert _main(release_repo, allowlist, "--json", str(report)) == 0
    payload = json.loads(report.read_text())
    assert payload["status"] == "passed"
    assert payload["summary"]["allowed"] == 2
    assert [item["allowed_by"] for item in payload["breaks"]] == [
        "evidence-rule-list",
        "evidence-rule-create",
    ]
    assert "(allowlist evidence-rule-create)" in capsys.readouterr().out


def test_stale_allowlist_entry_fails(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.json"
    allowlist = _allowlist_file(tmp_path, _entry())

    assert _main(release_repo, allowlist, "--json", str(report)) == 1

    payload = json.loads(report.read_text())
    assert payload["passed"] is False
    assert payload["breaks"] == []
    assert [entry["id"] for entry in payload["stale_allowlist"]] == [
        "notes-shift-dates-removed"
    ]
    captured = capsys.readouterr()
    assert "Stale allowlist entries" in captured.out
    assert "notes-shift-dates-removed" in captured.out
    assert "match no break" in captured.err


def test_report_lists_operation_and_pointer_and_no_document_values(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    head = _base()
    request = _schemas(head)["NoteRequest"]["properties"]
    request.pop("shift_dates")
    request["text"]["maxLength"] = 500
    request["language"]["enum"] = ["en"]
    _params(head)[1]["required"] = True
    response = _schemas(head)["NoteResponse"]["properties"]
    response["status"]["enum"] = ["ok"]
    response["evidence"] = {"type": "array", "items": {"type": "string"}}
    _schemas(head)["Problem"]["properties"].pop("code")
    head["paths"]["/notes"].pop("get")
    head["paths"].pop("/notes/{note_id}")
    _write_document(release_repo, head)
    report = tmp_path / "report.json"

    assert _main(release_repo, _allowlist_file(tmp_path), "--json", str(report)) == 1

    rendered = report.read_text()
    printed = capsys.readouterr()
    payload = json.loads(rendered)
    assert payload["breaks"]
    for item in payload["breaks"]:
        assert set(item) == {"code", "operation", "pointer", "allowed_by"}
        assert item["code"] in diff_tool.BREAK_CODES
        method, path = item["operation"].split(" ", 1)
        assert item["pointer"].startswith(
            "/paths/" + path.replace("/", "~1") + "/" + method.lower()
        )
    for text in (rendered, printed.out, printed.err):
        for sentinel in SENTINELS:
            assert sentinel not in text


def test_json_to_stdout_keeps_the_summary_on_stderr(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _main(release_repo, _allowlist_file(tmp_path), "--json", "-") == 0

    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "passed"
    assert "REST contract: v4.3.0 -> WORKTREE" in captured.err


def test_head_ref_compares_a_commit_instead_of_the_worktree(
    release_repo: Path, tmp_path: Path
) -> None:
    _drop_evidence_rule(release_repo)
    _commit(release_repo, "drop evidence rule")
    _write_document(release_repo, _base())

    allowlist = _allowlist_file(tmp_path)
    assert _main(release_repo, allowlist) == 0
    assert _main(release_repo, allowlist, "--head-ref", "HEAD") == 1


def test_latest_series_tag_picks_the_newest_stable_patch(release_repo: Path) -> None:
    for tag in ("v4.2.9", "v4.3.2", "v4.3.10", "v4.3.11-rc1", "v4.30.0", "v5.0.0"):
        _git(release_repo, "tag", tag)

    assert diff_tool.latest_series_tag(release_repo, "4.3") == "v4.3.10"
    assert diff_tool.latest_series_tag(release_repo, "4.2") == "v4.2.9"
    assert diff_tool.latest_series_tag(release_repo, "3.9") is None
    with pytest.raises(diff_tool.OpenApiDiffError, match="MAJOR.MINOR"):
        diff_tool.latest_series_tag(release_repo, "4.3.0")


def test_missing_series_tag_skips_only_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "untagged"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _write_document(repo, _base())
    _commit(repo, "candidate", tags=("v4.2.0", "v4.3.0-rc1"))
    allowlist = _allowlist_file(tmp_path)
    report = tmp_path / "skip.json"

    assert _main(repo, allowlist) == 2
    assert "no stable v4.3.* release tag" in capsys.readouterr().err

    assert _main(repo, allowlist, "--skip-missing-base", "--json", str(report)) == 0
    assert "skipped: no stable v4.3.* release tag" in capsys.readouterr().out
    assert json.loads(report.read_text()) == {
        "schema_version": 1,
        "status": "skipped",
        "passed": None,
        "reason_code": "base_tag_missing",
        "base_series": "4.3",
    }

    assert _main(repo, allowlist, "--base-ref", "v4.2.0") == 0


def test_unreadable_base_document_is_an_error(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (release_repo / DOCUMENT).unlink()
    _write_document(release_repo / "elsewhere", _base())
    _commit(release_repo, "move the document")
    _git(release_repo, "tag", "v4.3.1")
    _write_document(release_repo, _base())

    assert _main(release_repo, _allowlist_file(tmp_path)) == 2
    assert f"{DOCUMENT} could not be read at v4.3.1" in capsys.readouterr().err


def test_invalid_documents_are_refused() -> None:
    with pytest.raises(diff_tool.OpenApiDiffError, match="paths"):
        diff_tool.diff_documents({"openapi": "3.1.0"}, _base())
    remote = _base()
    _post(remote)["requestBody"]["content"]["application/json"]["schema"] = {
        "$ref": "https://example.org/schemas/note.json"
    }
    with pytest.raises(diff_tool.OpenApiDiffError, match="local"):
        diff_tool.diff_documents(_base(), remote)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": "Has Spaces"}, "lowercase id"),
        ({"operation": "FETCH /notes"}, "operation"),
        ({"operation": "POST notes"}, "operation"),
        ({"pointer": "/paths/~1other/post/requestBody"}, "under its operation"),
        ({"pointer": "/paths/~1notes/postal"}, "under its operation"),
        ({"issue": 0}, "issue number"),
        ({"issue": True}, "issue number"),
        ({"issue": "5170"}, "issue number"),
        ({"migration_anchor": "docs/migration/4.2-to-4.3.md#x"}, "4.3-to-5.0.md"),
        ({"migration_anchor": "docs/migration/4.3-to-5.0.md"}, "4.3-to-5.0.md"),
        ({"reason": "extra key"}, "unknown: reason"),
    ],
)
def test_allowlist_entries_are_validated(
    tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(diff_tool.OpenApiDiffError, match=message):
        diff_tool.load_allowlist(_allowlist_file(tmp_path, _entry(**overrides)))


def test_allowlist_needs_every_key_and_a_breaks_list(tmp_path: Path) -> None:
    entry = _entry()
    del entry["issue"]
    with pytest.raises(diff_tool.OpenApiDiffError, match="missing: issue"):
        diff_tool.load_allowlist(_allowlist_file(tmp_path, entry))
    with pytest.raises(diff_tool.OpenApiDiffError, match="must be an object"):
        diff_tool.load_allowlist(_allowlist_file(tmp_path, ["not", "an", "entry"]))
    for payload in ([], {"entries": []}, {"breaks": {}}):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(diff_tool.OpenApiDiffError, match="breaks list"):
            diff_tool.load_allowlist(bad)
    with pytest.raises(diff_tool.OpenApiDiffError, match="could not read"):
        diff_tool.load_allowlist(tmp_path / "missing.json")


def test_allowlist_rejects_repeated_ids_and_breaks(tmp_path: Path) -> None:
    with pytest.raises(diff_tool.OpenApiDiffError, match="repeats an id"):
        diff_tool.load_allowlist(
            _allowlist_file(tmp_path, _entry(), _entry(pointer=OP + "/requestBody"))
        )
    with pytest.raises(diff_tool.OpenApiDiffError, match="operation and pointer"):
        diff_tool.load_allowlist(
            _allowlist_file(tmp_path, _entry(), _entry(id="same-break-again"))
        )


def test_committed_allowlist_is_valid_and_links_the_migration_guide() -> None:
    raw = json.loads(diff_tool.DEFAULT_ALLOWLIST.read_text(encoding="utf-8"))
    entries = diff_tool.load_allowlist(diff_tool.DEFAULT_ALLOWLIST)

    assert set(raw) == {"breaks"}
    assert diff_tool.DEFAULT_ALLOWLIST == (
        ROOT / "scripts" / "release" / "openapi_break_allowlist.json"
    )
    for entry in entries:
        assert _migration_anchor_issue(ROOT, entry.migration_anchor) is None


def test_check_is_offline_and_never_imports_openmed(
    release_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drop_evidence_rule(release_repo)
    imported_before = set(sys.modules)
    original_import = builtins.__import__

    def reject_openmed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "openmed" or name.startswith("openmed."):
            raise AssertionError(f"OpenAPI diff imported {name}")
        return original_import(name, globals, locals, fromlist, level)

    def reject_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("OpenAPI diff opened a network socket")

    monkeypatch.setattr(builtins, "__import__", reject_openmed_import)
    monkeypatch.setattr(socket, "socket", reject_network)
    monkeypatch.setattr(socket, "create_connection", reject_network)

    diff = diff_tool.compare_refs(release_repo, "v4.3.0")

    assert diff.failing
    assert not {name for name in set(sys.modules) - imported_before} & {"openmed"}


def test_release_candidate_workflow_runs_the_rest_diff() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/sdk-release-candidate.yml").read_text("utf-8")
    )
    job = workflow["jobs"]["readiness"]
    step = next(
        item
        for item in job["steps"]
        if item.get("name") == "Diff the REST contract against the latest 4.3 release"
    )

    assert job["steps"][0]["with"]["fetch-depth"] == 0
    assert step["if"] == "steps.candidate.outputs.evaluate == 'true'"
    assert "python scripts/release/openapi_release_diff.py" in step["run"]
    assert "--base-series 4.3" in step["run"]
    assert "--skip-missing-base" in step["run"]
    assert '--head-ref "$CANDIDATE_SHA"' in step["run"]
    trigger = workflow[True]["pull_request"]["paths"]
    assert "scripts/release/openapi_release_diff.py" in trigger


@pytest.mark.slow
def test_committed_contract_has_no_unallowlisted_break_since_the_latest_43_tag() -> (
    None
):
    try:
        base = diff_tool.latest_series_tag(ROOT, diff_tool.DEFAULT_BASE_SERIES)
    except diff_tool.OpenApiDiffError:
        base = None
    if base is None:
        pytest.skip("no v4.3.* release tag is available in this checkout")

    diff = diff_tool.compare_refs(
        ROOT, base, allowlist=diff_tool.load_allowlist(diff_tool.DEFAULT_ALLOWLIST)
    )

    assert [item.to_dict() for item in diff.failing] == []
    assert [entry.id for entry in diff.stale_allowlist] == []
