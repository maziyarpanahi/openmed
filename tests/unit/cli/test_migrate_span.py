"""The ``openmed migrate`` span rule (``span 1 -> 2``) and ``--write`` mode."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from openmed.cli import migrate as migrate_cli
from openmed.cli.main import main
from openmed.core.record_migrations import RecordMigrationRefused, default_registry
from openmed.core.schemas import OpenMedSpan, load_schema
from openmed.core.schemas.span import (
    SPAN_EVIDENCE_MIGRATION_RULE,
    migrate_span_v1,
    unknown_span_evidence_keys,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "migrations" / "span" / "1-to-2"
LEDGER_FIXTURE = (
    ROOT
    / "tests"
    / "fixtures"
    / "migrations"
    / "dp_budget_ledger"
    / "unversioned-to-v1"
)
SPAN_VALIDATOR = Draft202012Validator(load_schema("span"))
VALUE_CANARY = "SYNTHETIC-VALUE-CANARY-5161"
FIXTURE_VALUES = (
    "synthetic-span-doc",
    "synthetic-record-id",
    "synthetic-patterns-1",
    "synthetic-checksum",
    "5e5e5e5e5e5e",
)


def _before() -> dict[str, Any]:
    return json.loads((FIXTURE / "before.json").read_text(encoding="utf-8"))


def _after() -> dict[str, Any]:
    return json.loads((FIXTURE / "after.json").read_text(encoding="utf-8"))


def _shifted(record: dict[str, Any], offset: int) -> dict[str, Any]:
    """Return a copy of a span record moved by ``offset`` characters."""

    shifted = copy.deepcopy(record)
    shifted["start"] += offset
    shifted["end"] += offset
    for ref in shifted["evidence"] if isinstance(shifted["evidence"], list) else ():
        if "location" in ref:
            ref["location"] = {"start": shifted["start"], "end": shifted["end"]}
    return shifted


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _tree(root: Path) -> dict[str, str]:
    state: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        key = str(path.relative_to(root))
        if path.is_symlink():
            state[key] = "link:" + os.readlink(path)
        elif path.is_file():
            state[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return state


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any, str]:
    code = main(["migrate", *argv, "--json"])
    out = capsys.readouterr().out
    return code, json.loads(out), out


def _assert_value_free(text: str, tmp_path: Path) -> None:
    for value in (*FIXTURE_VALUES, VALUE_CANARY, str(tmp_path)):
        assert value not in text


def test_migrate_span_fixture_yields_the_expected_valid_v2_span() -> None:
    before = _before()
    original = copy.deepcopy(before)

    migrated = migrate_span_v1(before)

    assert before == original
    assert migrated == _after()
    SPAN_VALIDATOR.validate(migrated)
    span = OpenMedSpan.from_dict(migrated)
    assert span.to_dict() == migrated
    own, stored = span.evidence
    assert (own.kind, own.digest, dict(own.location)) == (
        "text_span",
        span.text_hash,
        {"start": span.start, "end": span.end},
    )
    assert stored.kind == "digest"
    assert span.detection == {
        "patterns_version": "synthetic-patterns-1",
        "rule": "synthetic-record-id",
        "source": "synthetic-fixture",
        "structure_valid": True,
        "token_count": 3,
        "validator": "synthetic-checksum",
    }
    assert unknown_span_evidence_keys(before) == ("token_count",)


def test_migrate_span_rule_is_registered_lossless_and_runs_once() -> None:
    registry = default_registry()
    (edge,) = registry.edges("span")

    assert (edge.from_version, edge.to_version, edge.lossless) == ("1", "2", True)
    assert SPAN_EVIDENCE_MIGRATION_RULE == "span 1 -> 2"
    first = registry.migrate_record(_before())
    assert first.report.schema_id == "span"
    assert first.report.status == "migrated"
    assert first.report.dropped == ()
    second = registry.migrate_record(first.record)
    assert second.report.status == "current"
    assert second.record == first.record
    with pytest.raises(ValueError, match="schema_version must be 1"):
        migrate_span_v1(first.record)


def test_migrate_span_keeps_order_and_skips_a_stored_copy_of_the_own_locator() -> None:
    before = _before()
    own = _after()["evidence"][0]
    before["evidence"]["refs"] = [own, *before["evidence"]["refs"]]

    migrated = migrate_span_v1(before)

    assert migrated["evidence"] == _after()["evidence"]


def test_migrate_span_empty_range_gets_no_text_locator() -> None:
    before = _before()
    before["end"] = before["start"]
    before["evidence"] = {"rule": "synthetic-record-id"}

    migrated = migrate_span_v1(before)

    assert migrated["evidence"] == []
    assert migrated["metadata"]["detection"]["rule"] == "synthetic-record-id"
    SPAN_VALIDATOR.validate(migrated)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        pytest.param(
            {"metadata": {"detection": {"rule": VALUE_CANARY}}},
            ValueError,
            id="conflicting-detection-value",
        ),
        pytest.param({"extra_field": VALUE_CANARY}, ValueError, id="extra-field"),
        pytest.param(
            {"metadata": {"detection": VALUE_CANARY}}, TypeError, id="detection-text"
        ),
        pytest.param(
            {"evidence": {"refs": VALUE_CANARY}}, TypeError, id="refs-not-a-list"
        ),
    ],
)
def test_migrate_span_refuses_records_it_cannot_convert_losslessly(
    change: dict[str, Any], error: type[Exception]
) -> None:
    before = {**_before(), **change}

    with pytest.raises(error) as caught:
        migrate_span_v1(before)

    assert VALUE_CANARY not in str(caught.value)
    with pytest.raises(RecordMigrationRefused) as refused:
        default_registry().migrate_record(before, schema_id="span")
    assert refused.value.refusal.reason == "migrator_failed"
    assert VALUE_CANARY not in str(refused.value)


def test_migrate_span_check_dry_run_reports_and_leaves_the_file_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_json(tmp_path / "span.json", _before())
    before = _tree(tmp_path)

    code, payload, out = _cli(capsys, "check", str(record))

    assert code == 0
    data = payload["data"]
    assert (data["schema_id"], data["source_version"], data["target_version"]) == (
        "span",
        "1",
        "2",
    )
    assert (data["status"], data["dry_run"], data["written"]) == (
        "migratable",
        True,
        False,
    )
    assert data["lossy"] is False
    assert data["unknown_span_evidence_keys"] == {"token_count": 1}
    assert _tree(tmp_path) == before
    _assert_value_free(out, tmp_path)


def test_migrate_span_check_write_replaces_the_file_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_json(tmp_path / "span.json", _before())
    os.chmod(record, 0o640)

    code, payload, out = _cli(capsys, "check", str(record), "--write")

    assert code == 0
    assert (payload["data"]["dry_run"], payload["data"]["written"]) == (False, True)
    assert json.loads(record.read_text(encoding="utf-8")) == _after()
    assert stat.S_IMODE(record.stat().st_mode) == 0o640
    assert sorted(path.name for path in tmp_path.iterdir()) == ["span.json"]
    _assert_value_free(out, tmp_path)

    written = _tree(tmp_path)
    code, payload, _ = _cli(capsys, "check", str(record), "--write")
    assert code == 0
    assert (payload["data"]["status"], payload["data"]["written"]) == (
        "current",
        False,
    )
    assert _tree(tmp_path) == written

    assert main(["migrate", "check", str(record), "--write"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "no file was written: the record is current"
    )


def test_migrate_span_check_write_refuses_lossy_chains_and_links(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "ledger.json"
    ledger.write_bytes((LEDGER_FIXTURE / "before.json").read_bytes())
    span = _write_json(tmp_path / "span.json", _before())
    (tmp_path / "alias.json").symlink_to(span)
    before = _tree(tmp_path)

    code, payload, _ = _cli(capsys, "check", str(ledger), "--write")
    assert code == 2
    assert payload["error"]["code"] == "migration_write_refused_lossy"
    code, payload, _ = _cli(capsys, "check", str(tmp_path / "alias.json"), "--write")
    assert code == 2
    assert payload["error"]["code"] == "record_write_refused"
    assert _tree(tmp_path) == before


def _span_store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    (root / "nested").mkdir(parents=True)
    v1, v2 = _before(), _after()
    rows = [
        json.dumps(v1),
        "",
        json.dumps(v2, indent=None, separators=(", ", ": ")),
        json.dumps(_shifted(v1, 40)),
    ]
    (root / "spans.jsonl").write_bytes(("\r\n".join(rows) + "\r\n").encode("utf-8"))
    _write_json(root / "array.json", [v1, v2])
    _write_json(root / "nested" / "single.json", _shifted(v1, 80))
    _write_json(root / "current.json", v2)
    return root


def test_migrate_span_records_dry_run_counts_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _span_store(tmp_path)
    before = _tree(tmp_path)

    code, payload, out = _cli(capsys, "records", str(root))

    assert code == 0
    data = payload["data"]
    assert (data["dry_run"], data["written"]) == (True, False)
    assert data["outcomes"]["migratable"] == 4
    assert data["outcomes"]["current"] == 3
    assert data["groups"] == [
        {"schema_id": "span", "version": "1", "outcome": "migratable", "count": 4},
        {"schema_id": "span", "version": "2", "outcome": "current", "count": 3},
    ]
    assert data["unknown_span_evidence_keys"] == {"token_count": 4}
    assert data["files"]["written"] == 0
    assert _tree(tmp_path) == before
    _assert_value_free(out, tmp_path)


def test_migrate_span_records_write_converts_every_file_and_is_idempotent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _span_store(tmp_path)
    current_bytes = (root / "current.json").read_bytes()

    code, payload, out = _cli(capsys, "records", str(root), "--write")

    assert code == 0
    data = payload["data"]
    assert (data["dry_run"], data["written"]) == (False, True)
    assert data["files"]["written"] == 3
    assert data["write_skipped"] == {}
    _assert_value_free(out, tmp_path)

    lines = (root / "spans.jsonl").read_bytes().split(b"\r\n")
    assert lines[1] == b"" and lines[-1] == b""
    assert lines[2] == json.dumps(
        _after(), indent=None, separators=(", ", ": ")
    ).encode("utf-8")
    rows = [json.loads(line) for line in lines if line]
    assert rows == [_after(), _after(), migrate_span_v1(_shifted(_before(), 40))]
    assert json.loads((root / "array.json").read_text(encoding="utf-8")) == [
        _after(),
        _after(),
    ]
    single = json.loads((root / "nested" / "single.json").read_text("utf-8"))
    assert single == migrate_span_v1(_shifted(_before(), 80))
    for record in [*rows, single]:
        SPAN_VALIDATOR.validate(record)
    assert (root / "current.json").read_bytes() == current_bytes
    assert not [path for path in root.rglob("*") if path.name.startswith(".openmed")]

    written = _tree(tmp_path)
    code, payload, _ = _cli(capsys, "records", str(root), "--write")
    assert code == 0
    assert payload["data"]["files"]["written"] == 0
    assert payload["data"]["outcomes"]["current"] == 7
    assert _tree(tmp_path) == written


def test_migrate_span_records_write_leaves_mixed_and_linked_files_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "store"
    root.mkdir()
    v1 = _before()
    (root / "mixed.jsonl").write_text(
        json.dumps(v1) + "\n" + '{"not": json\n', encoding="utf-8"
    )
    ledger = json.loads((LEDGER_FIXTURE / "before.json").read_text("utf-8"))
    _write_json(root / "lossy.json", [v1, ledger])
    target = _write_json(root / "target.json", v1)
    (root / "alias.json").symlink_to(target)
    os.link(_write_json(tmp_path / "linked-source.json", v1), root / "linked.json")
    before = _tree(root)

    code, payload, _ = _cli(capsys, "records", str(root), "--write")

    assert code == 0
    data = payload["data"]
    assert data["write_skipped"] == {
        "hard_linked_file": 1,
        "lossy_records": 1,
        "symlinked_file": 1,
        "unmigratable_records": 1,
    }
    after = _tree(root)
    for name in ("mixed.jsonl", "lossy.json", "linked.json", "alias.json"):
        assert after[name] == before[name]
    # The link is never replaced; its target is migrated under its own name.
    assert data["files"]["written"] == 1
    assert json.loads(target.read_text("utf-8")) == _after()


def test_migrate_span_records_write_failure_keeps_the_original(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "store"
    root.mkdir()
    _write_json(root / "span.json", _before())
    before = _tree(root)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError("synthetic rename failure")

    monkeypatch.setattr(migrate_cli.os, "replace", refuse)
    code, payload, out = _cli(capsys, "records", str(root), "--write")

    assert code == 1
    assert payload["outcome"] == "check_failed"
    assert payload["data"]["write_skipped"] == {"write_failed": 1}
    assert _tree(root) == before
    assert "synthetic rename failure" not in out


def test_migrate_span_atomic_replace_refuses_a_changed_file(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "span.json", _before())
    seen = path.stat()
    path.write_text(json.dumps(_before()) + " ", encoding="utf-8")
    changed = path.read_bytes()

    with pytest.raises(migrate_cli.FileChangedError):
        migrate_cli.replace_file_atomically(path, b"{}", expected=seen)

    assert path.read_bytes() == changed
    assert sorted(item.name for item in tmp_path.iterdir()) == ["span.json"]


def test_migrate_span_unknown_keys_are_reported_by_name_and_count_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "store"
    root.mkdir()
    record = _before()
    record["evidence"] = {
        "rule": "synthetic-record-id",
        "free_note": VALUE_CANARY,
        f"key with {VALUE_CANARY}": 1,
    }
    _write_json(root / "one.json", record)
    _write_json(root / "two.json", {**record, "doc_id": "synthetic-span-doc-2"})

    code, payload, json_out = _cli(capsys, "records", str(root))
    assert main(["migrate", "records", str(root)]) == 0
    human_out = capsys.readouterr().out

    assert code == 0
    assert payload["data"]["unknown_span_evidence_keys"] == {
        "<unreportable>": 2,
        "free_note": 2,
    }
    assert "unknown span evidence keys: <unreportable> 2, free_note 2" in human_out
    for text in (json_out, human_out):
        _assert_value_free(text, tmp_path)
    migrated = migrate_span_v1(record)
    assert migrated["metadata"]["detection"]["free_note"] == VALUE_CANARY
