"""``openmed router stage|promote|rollback|status`` commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from openmed.cli.main import main
from openmed.cli.router_versions import add_router_version_commands
from openmed.core.audit_chain import AuditChain, verify_chain
from openmed.service.model_router import RouteTableStore, version_digest

ENDPOINT = "http://127.0.0.1:8081/v1/chat/completions"

LOCAL_TABLE: dict[str, Any] = {
    "providers": [
        {
            "provider_id": "local-summarizer",
            "api_shape": "openmed_local",
            "egress_class": "local_only",
        }
    ],
    "routes": [
        {
            "route_id": "proxy-summaries",
            "surface": "proxy",
            "tasks": ["summarize"],
            "models": ["summarizer"],
            "providers": ["local-summarizer"],
            "data_class": "redacted_text",
        }
    ],
}
LOOPBACK_TOML = f"""
[[providers]]
provider_id = "loopback-chat"
api_shape = "openai_chat"
egress_class = "loopback"
endpoint = "{ENDPOINT}"

[[routes]]
route_id = "proxy-summaries"
surface = "proxy"
tasks = ["summarize"]
models = ["summarizer"]
providers = ["loopback-chat"]
data_class = "redacted_text"
"""


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any, str]:
    code = main([*argv, "--json"])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def _files(tmp_path: Path) -> tuple[Path, Path, Path]:
    json_table = tmp_path / "local.json"
    json_table.write_text(json.dumps(LOCAL_TABLE))
    toml_table = tmp_path / "loopback.toml"
    toml_table.write_text(LOOPBACK_TOML)
    return json_table, toml_table, tmp_path / "store"


def test_stage_promote_rollback_status_round_trip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_table, toml_table, store = _files(tmp_path)
    chain = tmp_path / "audit-chain.json"

    code_a, staged_a, _ = _run(
        capsys, "router", "stage", str(json_table), "--store", str(store)
    )
    code_b, staged_b, _ = _run(
        capsys, "router", "stage", str(toml_table), "--store", str(store)
    )
    digest_a = staged_a["data"]["digest"]
    digest_b = staged_b["data"]["digest"]
    promote_a = _run(
        capsys,
        "router",
        "promote",
        digest_a,
        "--store",
        str(store),
        "--audit-chain",
        str(chain),
    )
    promote_b = _run(
        capsys,
        "router",
        "promote",
        digest_b,
        "--store",
        str(store),
        "--audit-chain",
        str(chain),
    )
    rollback = _run(
        capsys, "router", "rollback", "--store", str(store), "--audit-chain", str(chain)
    )
    status = _run(capsys, "router", "status", "--store", str(store))

    assert code_a == code_b == 0
    assert digest_a == version_digest(LOCAL_TABLE)
    assert staged_a["command"] == "router stage"
    assert staged_a["data"]["table_digest"].startswith("sha256:")
    assert [result[0] for result in (promote_a, promote_b, rollback, status)] == [0] * 4
    assert promote_b[1]["data"]["from_digest"] == digest_a
    assert rollback[1]["command"] == "router rollback"
    assert rollback[1]["data"]["to_digest"] == digest_a
    assert status[1]["data"] == {
        "active": digest_a,
        "previous": digest_b,
        "last_known_good": digest_a,
        "sequence": 3,
        "versions": 2,
    }
    loaded = AuditChain.load(chain)
    assert verify_chain(loaded).is_valid
    assert len(loaded.entries) == 3
    rendered = json.dumps([staged_a, staged_b, promote_a, promote_b, rollback, status])
    rendered += chain.read_text()
    for secret in (ENDPOINT, "127.0.0.1", str(tmp_path)):
        assert secret not in rendered


def test_promote_of_an_invalid_table_is_refused_and_pointer_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_table, _, store = _files(tmp_path)
    _, staged, _ = _run(
        capsys, "router", "stage", str(json_table), "--store", str(store)
    )
    _run(capsys, "router", "promote", staged["data"]["digest"], "--store", str(store))
    invalid = dict(
        LOCAL_TABLE, routes=[dict(LOCAL_TABLE["routes"][0], providers=["missing"])]
    )
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(invalid))

    code, refused, _ = _run(capsys, "router", "stage", str(bad), "--store", str(store))
    not_found = _run(
        capsys, "router", "promote", version_digest(invalid), "--store", str(store)
    )

    assert code == 1
    assert refused["ok"] is False
    assert refused["error"]["code"] == "invalid_route_table"
    assert (
        "(provider_not_declared at /routes/0/providers/0)"
        in refused["error"]["message"]
    )
    assert not_found[0] == 1
    assert not_found[1]["error"]["code"] == "version_not_found"
    assert RouteTableStore(store).pointer().active == staged["data"]["digest"]


def test_rollback_without_target_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, refused, _ = _run(
        capsys, "router", "rollback", "--store", str(tmp_path / "store")
    )

    assert code == 1
    assert refused["error"]["code"] == "no_rollback_target"


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("table.json", "{not json", "invalid_json"),
        ("table.toml", "= broken", "invalid_toml"),
        ("table.json", "[1, 2]", "invalid_document"),
        ("table.yaml", "routes: []", "unsupported_route_table_format"),
    ],
    ids=["json", "toml", "list", "yaml"],
)
def test_unreadable_table_files_are_usage_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    content: str,
    expected: str,
) -> None:
    # File-level codes match ``openmed router check``.
    path = tmp_path / name
    path.write_text(content)

    code, refused, _ = _run(
        capsys, "router", "stage", str(path), "--store", str(tmp_path / "s")
    )
    missing = _run(
        capsys,
        "router",
        "stage",
        str(tmp_path / "absent.json"),
        "--store",
        str(tmp_path / "s"),
    )

    assert code == missing[0] == 2
    assert refused["error"]["code"] == expected
    assert missing[1]["error"]["code"] == "route_table_unreadable"
    assert content not in json.dumps(refused)
    assert str(tmp_path) not in json.dumps(refused) + json.dumps(missing[1])


def test_corrupt_audit_chain_blocks_the_transition(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_table, _, store = _files(tmp_path)
    _, staged, _ = _run(
        capsys, "router", "stage", str(json_table), "--store", str(store)
    )
    chain = tmp_path / "audit-chain.json"
    chain.write_text("{}")

    code, refused, _ = _run(
        capsys,
        "router",
        "promote",
        staged["data"]["digest"],
        "--store",
        str(store),
        "--audit-chain",
        str(chain),
    )

    assert code == 1
    assert refused["error"]["code"] == "audit_unavailable"
    assert RouteTableStore(store).pointer().active is None


def test_human_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_table, _, store = _files(tmp_path)

    assert main(["router", "stage", str(json_table), "--store", str(store)]) == 0
    staged = capsys.readouterr().out
    digest = staged.split()[-1]
    assert main(["router", "promote", digest, "--store", str(store)]) == 0
    promoted = capsys.readouterr().out
    assert main(["router", "status", "--store", str(store)]) == 0
    status = capsys.readouterr().out

    assert staged.startswith("staged sha256:")
    assert promoted.startswith(f"promote #1: - -> {digest}")
    assert f"active: {digest}" in status


def test_router_group_is_shared_with_other_registrars() -> None:
    parser = argparse.ArgumentParser(prog="openmed")
    subparsers = parser.add_subparsers(dest="command")
    router = subparsers.add_parser("router", help="Manage model-router route tables.")
    router_sub = router.add_subparsers(dest="router_command", required=True)
    router_sub.add_parser("check", help="Another router command.")

    add_router_version_commands(subparsers)

    assert set(router_sub.choices) == {
        "check",
        "stage",
        "promote",
        "rollback",
        "status",
    }
    fresh = argparse.ArgumentParser(prog="openmed")
    fresh_sub = fresh.add_subparsers(dest="command")
    add_router_version_commands(fresh_sub)
    assert "router" in fresh_sub.choices
