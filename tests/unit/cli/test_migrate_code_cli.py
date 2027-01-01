"""Tests for ``openmed migrate code``, the 5.0 source codemod.

Every fixture is synthetic source text. Each rule has an input and the exact
expected output, so a regression names the edit that changed, and the
negative controls pin the sites the codemod must report instead of rewriting.
"""

from __future__ import annotations

import ast
import json
import os
import stat
from pathlib import Path

import pytest

from openmed.cli.main import main
from openmed.cli.migrate_code import (
    FHIR_BULK_MODULE,
    LEGACY_FHIR_BULK_MODULE,
    rewrite_source,
)

OLD = LEGACY_FHIR_BULK_MODULE
NEW = FHIR_BULK_MODULE
SOURCE_CANARY = "SYNTHETIC_SOURCE_CANARY_5181"


def _codes(text: str) -> list[str]:
    return [finding.code for finding in rewrite_source(text)[2]]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "openmed.deidentify(note, shift_dates=True, date_shift_days=30)\n",
            'openmed.deidentify(note, method="shift_dates", date_shift_days=30)\n',
            id="true-becomes-method",
        ),
        pytest.param(
            "deidentify(note, method='shift_dates', shift_dates=True)\n",
            "deidentify(note, method='shift_dates')\n",
            id="redundant-true-dropped",
        ),
        pytest.param(
            "deidentify(note, method='mask', shift_dates=False)\n",
            "deidentify(note, method='mask')\n",
            id="false-dropped",
        ),
        pytest.param(
            "await adeidentify(shift_dates=None, text=note)\n",
            "await adeidentify(text=note)\n",
            id="none-dropped-first-argument",
        ),
        pytest.param(
            "StreamingDeidentifier(shift_dates=True)\n",
            'StreamingDeidentifier(method="shift_dates")\n',
            id="streaming-class",
        ),
        pytest.param(
            "DocumentStreamDeidentifier(shift_dates=False,)\n",
            "DocumentStreamDeidentifier()\n",
            id="only-argument-with-trailing-comma",
        ),
        pytest.param(
            "PrivacyGatewayConfig(keep_year=True, shift_dates=True)\n",
            'PrivacyGatewayConfig(keep_year=True, method="shift_dates")\n',
            id="gateway-config",
        ),
        pytest.param(
            "server.openmed_deidentify(note, shift_dates=True)\n",
            'server.openmed_deidentify(note, method="shift_dates")\n',
            id="mcp-tool-function",
        ),
        pytest.param(
            "deidentify(note,  # first\n    shift_dates=False)\n",
            "deidentify(note,  # first\n    )\n",
            id="comment-before-last-argument-kept",
        ),
    ],
)
def test_migrate_code_rewrites_the_shift_dates_alias(before, after):
    rewritten, edits, findings = rewrite_source(before)

    assert rewritten == after
    assert {edit.rule for edit in edits} == {"shift-dates-alias"}
    assert findings == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(f"import {OLD}\n", f"import {NEW}\n", id="import"),
        pytest.param(
            f"import {OLD} as bulk\n", f"import {NEW} as bulk\n", id="import-as"
        ),
        pytest.param(
            f"from {OLD} import BulkGatewayConfig, deidentify_ndjson  # gateway\n",
            f"from {NEW} import BulkGatewayConfig, deidentify_ndjson  # gateway\n",
            id="from-import",
        ),
        pytest.param(
            f"from {OLD} import (\n    deidentify_ndjson,  # stream\n)\n",
            f"from {NEW} import (\n    deidentify_ndjson,  # stream\n)\n",
            id="from-import-parenthesised",
        ),
        pytest.param(
            "from openmed.interop import fhir_bulk\n",
            "from openmed.interop.fhir import bulk as fhir_bulk\n",
            id="from-package-import-module",
        ),
        pytest.param(
            "from openmed.interop import fhir_bulk as legacy\n",
            "from openmed.interop.fhir import bulk as legacy\n",
            id="from-package-import-module-as",
        ),
        pytest.param(
            f"run = {OLD}.deidentify_ndjson\n",
            f"run = {NEW}.deidentify_ndjson\n",
            id="dotted-reference",
        ),
        pytest.param(
            f"module = importlib.import_module('{OLD}')\n",
            f"module = importlib.import_module('{NEW}')\n",
            id="module-string",
        ),
        pytest.param(
            f'entry = "{OLD}:deidentify_ndjson"\n',
            f'entry = "{NEW}:deidentify_ndjson"\n',
            id="entry-point-string",
        ),
    ],
)
def test_migrate_code_rewrites_the_fhir_bulk_module(before, after):
    rewritten, edits, findings = rewrite_source(before)

    assert rewritten == after
    assert {edit.rule for edit in edits} == {"fhir-bulk-module"}
    assert findings == []


def test_migrate_code_rewrites_the_mcp_auth_alias():
    before = "server = create_mcp_server(host=host, auth_config=config)\n"

    rewritten, edits, findings = rewrite_source(before)

    assert rewritten == (
        "server = create_mcp_server(host=host, authorization_config=config)\n"
    )
    assert [edit.code for edit in edits] == ["auth_config_renamed"]
    assert findings == []


def test_migrate_code_leaves_comments_and_layout_untouched():
    before = (
        "# -*- coding: utf-8 -*-\n"
        '"""Module docstring naming shift_dates=True stays as written."""\n'
        "\n"
        "import openmed  # keep this comment\n"
        "\n"
        "\n"
        "def run(note,   flag):  # odd spacing kept\n"
        "    label = 'héllo wörld'; out = openmed.deidentify(note, shift_dates=True)\n"
        "    out = openmed.deidentify(\n"
        "        note,\n"
        "        method = 'shift_dates' ,  # spaced\n"
        "        shift_dates=True,  # explain the alias\n"
        "        date_shift_days=30,\n"
        "    )\n"
        "    other = openmed.deidentify(note,\n"
        "                               shift_dates=False)\n"
        "    # shift_dates=True in a comment is not code\n"
        "    return label, out, other\n"
    )
    after = (
        "# -*- coding: utf-8 -*-\n"
        '"""Module docstring naming shift_dates=True stays as written."""\n'
        "\n"
        "import openmed  # keep this comment\n"
        "\n"
        "\n"
        "def run(note,   flag):  # odd spacing kept\n"
        "    label = 'héllo wörld'; out = openmed.deidentify("
        'note, method="shift_dates")\n'
        "    out = openmed.deidentify(\n"
        "        note,\n"
        "        method = 'shift_dates' ,  # spaced\n"
        "        # explain the alias\n"
        "        date_shift_days=30,\n"
        "    )\n"
        "    other = openmed.deidentify(note)\n"
        "    # shift_dates=True in a comment is not code\n"
        "    return label, out, other\n"
    )

    rewritten, edits, findings = rewrite_source(before)

    assert rewritten == after
    assert len(edits) == 3
    assert findings == []


def test_migrate_code_removes_an_own_line_argument_and_keeps_line_endings():
    before = (
        "result = deidentify(\r\n"
        "    note,\r\n"
        "    method='shift_dates',\r\n"
        "    shift_dates=True,\r\n"
        ")\r\n"
    )

    rewritten, _, _ = rewrite_source(before)

    assert rewritten == (
        "result = deidentify(\r\n    note,\r\n    method='shift_dates',\r\n)\r\n"
    )


@pytest.mark.parametrize(
    ("source", "code"),
    [
        pytest.param(
            "deidentify(note, shift_dates=flag)\n",
            "shift_dates_dynamic",
            id="variable",
        ),
        pytest.param(
            "deidentify(note, shift_dates=settings.shift)\n",
            "shift_dates_dynamic",
            id="attribute",
        ),
        pytest.param(
            "deidentify(note, method='mask', shift_dates=True)\n",
            "shift_dates_method_conflict",
            id="explicit-other-method",
        ),
        pytest.param(
            "deidentify(note, 'hash', shift_dates=True)\n",
            "shift_dates_method_conflict",
            id="positional-other-method",
        ),
        pytest.param(
            "deidentify(note, method=chosen, shift_dates=True)\n",
            "shift_dates_method_conflict",
            id="variable-method",
        ),
        pytest.param(
            "deidentify(note, shift_dates=True, **options)\n",
            "shift_dates_method_unknown",
            id="method-may-come-from-kwargs",
        ),
        pytest.param(
            "deidentify(note, method='shift_dates', shift_dates=False)\n",
            "shift_dates_false_with_shift_method",
            id="false-next-to-shift-method",
        ),
        pytest.param(
            "pipeline.run(note, shift_dates=True)\n",
            "shift_dates_unknown_callee",
            id="unknown-callee",
        ),
        pytest.param(
            "functools.partial(deidentify, shift_dates=True)\n",
            "shift_dates_unknown_callee",
            id="partial",
        ),
        pytest.param(
            "deidentify(note, 'mask', 'model', 0.7, False, True)\n",
            "positional_arguments_shifted",
            id="positional-shift-dates-slot",
        ),
        pytest.param(
            "PrivacyGatewayConfig('mask', None, 0.7, False, 30)\n",
            "positional_arguments_shifted",
            id="gateway-positional",
        ),
        pytest.param(
            "create_mcp_server(auth_config=config, authorization_config=config)\n",
            "auth_config_conflict",
            id="both-authorization-names",
        ),
        pytest.param(
            "from openmed.interop import fhir_bulk, openmrs\n",
            "fhir_bulk_reference",
            id="mixed-package-import",
        ),
        pytest.param(
            "from openmed import interop\nrun = interop.fhir_bulk.iter_ndjson\n",
            "fhir_bulk_reference",
            id="unresolved-module-attribute",
        ),
        pytest.param(
            "DocumentStreamDeidentifier(shift_dates=False  # legacy\n)\n",
            "layout_not_rewritten",
            id="comment-before-closing-parenthesis",
        ),
    ],
)
def test_migrate_code_reports_ambiguous_sites_without_rewriting(source, code):
    rewritten, edits, findings = rewrite_source(source)

    assert rewritten == source
    assert edits == []
    assert [finding.code for finding in findings] == [code]


def test_migrate_code_ignores_unrelated_names():
    source = (
        "create_privacy_proxy_app(auth_config=config)\n"
        "redact(entity, 'shift_dates', date_shift_days=30)\n"
        "EgressPurpose.FHIR_BULK\n"
        f"text = 'Import {OLD} in 4.3 code'\n"
    )

    assert rewrite_source(source) == (source, [], [])


def test_migrate_code_is_idempotent():
    source = (
        f"from {OLD} import iter_ndjson\n"
        "deidentify(note, shift_dates=True)\n"
        "create_mcp_server(auth_config=config)\n"
    )
    once, edits, _ = rewrite_source(source)

    assert len(edits) == 3
    assert rewrite_source(once) == (once, [], [])
    ast.parse(once)


def _write(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))
    return path


def test_migrate_code_dry_run_prints_a_diff_and_writes_nothing(tmp_path, capsys):
    source = _write(tmp_path / "pkg" / "app.py", "deidentify(note, shift_dates=True)\n")
    before = source.read_bytes()
    before_mtime = source.stat().st_mtime_ns

    status = main(["migrate", "code", str(tmp_path)])

    out = capsys.readouterr().out
    assert status == 0
    assert f"--- {source.as_posix()}" in out
    assert "-deidentify(note, shift_dates=True)" in out
    assert '+deidentify(note, method="shift_dates")' in out
    assert "dry run; rerun with --write to apply" in out
    assert source.read_bytes() == before
    assert source.stat().st_mtime_ns == before_mtime
    assert sorted(path.name for path in source.parent.iterdir()) == ["app.py"]


def test_migrate_code_write_replaces_files_atomically(tmp_path, capsys):
    source = _write(
        tmp_path / "app.py",
        "# -*- coding: latin-1 -*-\n"
        "label = 'café'\n"
        "create_mcp_server(auth_config=config)\n",
        encoding="latin-1",
    )
    os.chmod(source, 0o640)

    status = main(["migrate", "code", str(source), "--write"])

    assert status == 0
    assert source.read_bytes() == (
        "# -*- coding: latin-1 -*-\n"
        "label = 'café'\n"
        "create_mcp_server(authorization_config=config)\n"
    ).encode("latin-1")
    assert stat.S_IMODE(source.stat().st_mode) == 0o640
    assert sorted(path.name for path in tmp_path.iterdir()) == ["app.py"]
    assert "files written" in capsys.readouterr().out


def test_migrate_code_keeps_a_byte_order_mark(tmp_path):
    source = tmp_path / "bom.py"
    source.write_bytes(b"\xef\xbb\xbfdeidentify(note, shift_dates=None)\n")

    assert main(["migrate", "code", str(source), "--write"]) == 0

    assert source.read_bytes() == b"\xef\xbb\xbfdeidentify(note)\n"


def test_migrate_code_reports_sites_and_exits_one_without_editing_them(
    tmp_path, capsys
):
    source = _write(
        tmp_path / "app.py",
        f"NOTE = '{SOURCE_CANARY}'\n"
        "deidentify(NOTE, shift_dates=flag)\n"
        "deidentify(NOTE, shift_dates=True)\n",
    )

    status = main(["migrate", "code", str(source), "--write", "--json"])

    envelope = json.loads(capsys.readouterr().out)
    assert status == 1
    assert envelope["outcome"] == "check_failed"
    data = envelope["data"]
    assert data["findings"] == [
        {
            "path": source.as_posix(),
            "line": 2,
            "column": 18,
            "rule": "shift-dates-alias",
            "code": "shift_dates_dynamic",
        }
    ]
    assert data["rewrites"] == {
        "shift-dates-alias": 1,
        "fhir-bulk-module": 0,
        "mcp-auth-config-alias": 0,
    }
    assert data["written"] is True and data["dry_run"] is False
    assert source.read_text(encoding="utf-8").splitlines()[1:] == [
        "deidentify(NOTE, shift_dates=flag)",
        'deidentify(NOTE, method="shift_dates")',
    ]
    serialized = json.dumps(envelope)
    assert SOURCE_CANARY not in serialized
    assert "NOTE" not in serialized


def test_migrate_code_walks_directories_and_skips_tooling_folders(tmp_path, capsys):
    alias = "deidentify(note, shift_dates=True)\n"
    kept = _write(tmp_path / "src" / "a.py", alias)
    _write(tmp_path / "src" / "notes.txt", alias)
    for folder in (".venv", ".git", "node_modules", "__pycache__", "build"):
        _write(tmp_path / folder / "b.py", alias)
    _write(tmp_path / "broken.py", "def broken(:\n")
    (tmp_path / "link.py").symlink_to(kept)

    status = main(["migrate", "code", str(tmp_path), "--json"])

    data = json.loads(capsys.readouterr().out)["data"]
    assert status == 1
    assert [change["path"] for change in data["changes"]] == [kept.as_posix()]
    assert data["skipped"] == [
        {"path": (tmp_path / "broken.py").as_posix(), "code": "syntax_error"},
        {"path": (tmp_path / "link.py").as_posix(), "code": "symlink"},
    ]
    assert data["files_scanned"] == 1


def test_migrate_code_rejects_a_missing_path(tmp_path, capsys):
    status = main(["migrate", "code", str(tmp_path / "missing"), "--json"])

    envelope = json.loads(capsys.readouterr().out)
    assert status == 2
    assert envelope["error"]["code"] == "path_not_found"
    assert "missing" not in envelope["error"]["message"]


def test_migrate_code_requires_a_path(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["migrate", "code"])

    assert raised.value.code == 2
    assert "PATH" in capsys.readouterr().err
