"""Bind a private-learning release packet to a real local Git commit."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openmed.eval.suites.private_learning_release import (
    BLOCKED,
    PRIVATE_LEARNING_RELEASE_CATALOGS,
    PRIVATE_LEARNING_RELEASE_EVIDENCE_SCHEMA_VERSION,
    PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION,
    READY,
    evaluate_private_learning_release,
    evidence_ref_for_item,
    packet_from_json,
    packet_to_json,
    sign_private_learning_evidence,
    verify_private_learning_release_packet,
)

_ROOT = Path(__file__).resolve().parents[2]
_EVIDENCE_KEY = b"integration-evidence-key-0123456789abcdef"
_PACKET_KEY = b"integration-packet-key-0123456789abcdefgh"
_EVALUATED_AT = "2026-11-29T12:00:00Z"


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Synthetic",
        "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic",
        "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
    }
    return subprocess.run(
        # This temporary repository uses a synthetic identity. A developer's
        # signing key must never be required to create its fixture commits.
        ["git", "-c", "commit.gpgSign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


def _inputs(commit: str) -> tuple[dict, list[dict]]:
    catalog = PRIVATE_LEARNING_RELEASE_CATALOGS["v4.2"]
    refs = {
        spec.item_id: evidence_ref_for_item(
            spec.item_id,
            _digest(spec.item_id),
            f"openmed.release.{spec.item_id}.v1",
        ).to_dict()
        for spec in catalog.items
        if not spec.ga_only
    }
    manifest = {
        "schema_version": PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION,
        "release": {"release_id": "v4.2", "git_commit": commit},
        "policy": {"max_evidence_age_seconds": 86_400},
        "items": [
            {
                **spec.contract(),
                "item_id": spec.item_id,
                "non_compensable": True,
                # GA-only items stay open in an experimental release.
                "required_evidence": refs.get(spec.item_id),
            }
            for spec in catalog.items
        ],
        "moved_work": [],
    }
    evidence = [
        sign_private_learning_evidence(
            {
                "schema_version": PRIVATE_LEARNING_RELEASE_EVIDENCE_SCHEMA_VERSION,
                "item_id": item_id,
                "evidence": ref,
                "source_commit": commit,
                "generated_at": "2026-11-29T10:00:00Z",
                "status": "passed",
            },
            _EVIDENCE_KEY,
        )
        for item_id, ref in refs.items()
    ]
    return manifest, evidence


@pytest.mark.integration
def test_packet_binds_checkout_commit_and_verifies_in_a_fresh_process(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README.txt").write_text("synthetic\n", encoding="utf-8")
    _git(repo, "add", "README.txt")
    _git(repo, "commit", "-q", "-m", "synthetic")
    commit = _git(repo, "rev-parse", "HEAD")
    manifest, evidence = _inputs(commit)

    packet = evaluate_private_learning_release(
        manifest,
        evidence,
        source_commit=commit,
        evaluated_at=_EVALUATED_AT,
        evidence_key=_EVIDENCE_KEY,
        packet_key=_PACKET_KEY,
    )
    assert packet["tag_decision"] == READY
    assert packet["ga_decision"] == BLOCKED

    packet_path = tmp_path / "packet.json"
    key_path = tmp_path / "packet.key"
    packet_path.write_text(packet_to_json(packet), encoding="utf-8")
    key_path.write_bytes(_PACKET_KEY)
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from openmed.eval.suites.private_learning_release import (\n"
        "    packet_from_json, verify_private_learning_release_packet)\n"
        "packet = packet_from_json(Path(sys.argv[1]).read_text('utf-8'))\n"
        "ok = verify_private_learning_release_packet(\n"
        "    packet, Path(sys.argv[2]).read_bytes())\n"
        "print(packet['tag_decision'] if ok else 'UNVERIFIED')\n"
    )
    # Nix supplies dependencies through PYTHONPATH. Prefer this checkout
    # while keeping those dependencies available to the verifier.
    pythonpath = os.pathsep.join(
        filter(None, (str(_ROOT), os.environ.get("PYTHONPATH")))
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(packet_path), str(key_path)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": pythonpath},
    )
    assert completed.stdout.strip() == READY

    # A new commit on the checkout makes the same manifest stale for release.
    (repo / "README.txt").write_text("changed\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "changed")
    moved_head = _git(repo, "rev-parse", "HEAD")
    rebound = evaluate_private_learning_release(
        manifest,
        evidence,
        source_commit=moved_head,
        evaluated_at=_EVALUATED_AT,
        evidence_key=_EVIDENCE_KEY,
        packet_key=_PACKET_KEY,
    )
    assert rebound["tag_decision"] == BLOCKED
    assert rebound["reason_codes"] == ["release_commit_mismatch"]
    assert rebound["source_commit"] == moved_head
    assert rebound["release"]["git_commit"] == commit
    assert verify_private_learning_release_packet(
        packet_from_json(packet_to_json(rebound)), _PACKET_KEY
    )
