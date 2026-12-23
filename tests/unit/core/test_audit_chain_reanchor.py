"""Re-anchoring pre-5.0 audit chains on the unified audit chain."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from openmed.core.audit_chain import AuditChain, AuditEventEntry, verify_chain
from openmed.core.audit_chain_legacy import (
    AUDIT_CHAIN_ANCHOR_EVENT,
    LEGACY_COMPLIANCE_CHAIN,
    LEGACY_COMPLIANCE_GENESIS_HASH,
    LEGACY_PART11_FORMAT,
    LegacyAuditChainError,
    detect_legacy_chain_format,
    reanchor_legacy_chain,
    verify_legacy_anchor,
    verify_legacy_part11_trail,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "audit_chain"
VALUE_CANARIES = ("run-synthetic-01", "reviewer-001", "synthetic-review", "pending")


def _bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _document(name: str) -> dict[str, Any]:
    return json.loads(_bytes(name))


def _encode(document: dict[str, Any]) -> bytes:
    return json.dumps(document, sort_keys=True).encode("utf-8")


def _expected_head(name: str) -> str:
    document = _document(name)
    if name == "legacy_compliance_chain.json":
        return document["records"][-1]["record_hash"]
    return document["head_hash"]


@pytest.mark.parametrize(
    ("name", "legacy_format", "version"),
    [
        ("legacy_compliance_chain.json", LEGACY_COMPLIANCE_CHAIN, None),
        ("part11_v1_trail.json", LEGACY_PART11_FORMAT, 1),
        ("v1_report_chain.json", "openmed.audit-chain", 1),
    ],
    ids=["compliance-payload", "part11-v1", "core-v1"],
)
def test_verified_legacy_chain_becomes_an_anchored_unified_chain(
    name: str, legacy_format: str, version: int | None
) -> None:
    data = _bytes(name)

    chain = reanchor_legacy_chain(data)

    assert chain.verify() and chain.version == 3
    assert len(chain.entries) == 1
    anchor = chain.entry_at(0)
    assert isinstance(anchor, AuditEventEntry)
    assert anchor.event_type == AUDIT_CHAIN_ANCHOR_EVENT
    assert anchor.payload["legacy_format"] == legacy_format
    assert anchor.payload.get("legacy_version") == version
    assert anchor.payload["legacy_head_hash"] == _expected_head(name)
    assert anchor.payload["legacy_document_hash"] == (
        "sha256:" + hashlib.sha256(data).hexdigest()
    )
    assert verify_legacy_anchor(chain, data).valid
    assert reanchor_legacy_chain(data).head_hash == chain.head_hash
    serialized = chain.to_json()
    for canary in VALUE_CANARIES:
        assert canary not in serialized


def test_anchored_chain_round_trips_and_keeps_its_anchor_as_it_grows(
    tmp_path: Path,
) -> None:
    data = _bytes("legacy_compliance_chain.json")
    chain = reanchor_legacy_chain(data)
    chain.append_event(
        "dsar.erasure_preview",
        {
            "subject_ref": "sha256:" + "a" * 64,
            "erasable_count": 0,
            "text_hashes": [],
            "destructive": False,
        },
    )
    reloaded = AuditChain.load(chain.write(tmp_path / "chain.json"))

    assert reloaded.verify() and len(reloaded.entries) == 2
    assert verify_legacy_anchor(reloaded.to_dict(), data).valid


@pytest.mark.parametrize(
    ("name", "mutate", "code", "sequence"),
    [
        (
            "legacy_compliance_chain.json",
            lambda d: d["records"][1]["payload"].update(erasable_count=7),
            "entry_hash_mismatch",
            1,
        ),
        (
            "legacy_compliance_chain.json",
            lambda d: d["records"].pop(0),
            "sequence_gap",
            0,
        ),
        (
            "part11_v1_trail.json",
            lambda d: d["records"][0].update(action="record.delete"),
            "entry_hash_mismatch",
            0,
        ),
        (
            "part11_v1_trail.json",
            lambda d: d["chain"]["records"][0]["payload"].update(
                reason_code="other-reason"
            ),
            "entry_hash_mismatch",
            0,
        ),
        (
            "part11_v1_trail.json",
            lambda d: d.update(notice="edited notice"),
            "chain_invalid",
            None,
        ),
        (
            "v1_report_chain.json",
            lambda d: d["entries"][1].update(report_hash="sha256:" + "1" * 64),
            "entry_hash_mismatch",
            1,
        ),
    ],
    ids=[
        "compliance-edited",
        "compliance-deleted",
        "part11-record-edited",
        "part11-chain-edited",
        "part11-notice-edited",
        "core-v1-edited",
    ],
)
def test_tampered_legacy_chain_is_refused_with_its_failing_sequence(
    name: str, mutate: Any, code: str, sequence: int | None
) -> None:
    document = _document(name)
    mutate(document)

    with pytest.raises(LegacyAuditChainError) as error:
        reanchor_legacy_chain(_encode(document))

    assert error.value.reason == "unverified"
    assert error.value.result is not None
    assert (error.value.result.code, error.value.sequence) == (code, sequence)
    if sequence is not None:
        assert f"at sequence {sequence}" in str(error.value)
    for canary in (*VALUE_CANARIES, "record.delete", "other-reason"):
        assert canary not in str(error.value)


def test_documents_that_are_not_pre_5_0_chains_are_refused() -> None:
    unified = reanchor_legacy_chain(_bytes("legacy_compliance_chain.json"))

    for document in (unified.to_dict(), {"records": []}, ["not", "a", "chain"]):
        assert detect_legacy_chain_format(document) is None
        with pytest.raises(LegacyAuditChainError) as error:
            reanchor_legacy_chain(_encode(document))  # type: ignore[arg-type]
        assert error.value.reason == "unrecognized"
    with pytest.raises(LegacyAuditChainError) as error:
        reanchor_legacy_chain(b"\xff not json")
    assert error.value.reason == "unreadable"


def test_anchor_check_fails_for_a_different_or_tampered_legacy_file() -> None:
    data = _bytes("legacy_compliance_chain.json")
    chain = reanchor_legacy_chain(data)

    reformatted = json.dumps(json.loads(data), indent=4).encode("utf-8")
    result = verify_legacy_anchor(chain, reformatted)
    assert not result.valid
    assert (result.code, result.sequence) == ("head_mismatch", 0)
    assert "legacy_document_hash" in result.reason

    other = verify_legacy_anchor(chain, _bytes("v1_report_chain.json"))
    assert not other.valid and other.code == "head_mismatch"

    tampered = json.loads(data)
    tampered["records"][0]["payload"]["entry_count"] = 5
    broken = verify_legacy_anchor(chain, _encode(tampered))
    assert not broken.valid
    assert (broken.code, broken.sequence) == ("entry_hash_mismatch", 0)


def test_anchor_check_requires_an_anchor_first_and_an_intact_chain() -> None:
    data = _bytes("legacy_compliance_chain.json")
    plain = AuditChain()
    plain.append_event(
        "dsar.erasure_preview",
        {
            "subject_ref": "sha256:" + "b" * 64,
            "erasable_count": 1,
            "text_hashes": [],
            "destructive": False,
        },
    )
    missing = verify_legacy_anchor(plain, data)
    assert not missing.valid and missing.code == "chain_invalid"

    document = reanchor_legacy_chain(data).to_dict()
    document["entries"][0]["payload"]["legacy_entry_count"] = 9
    edited = verify_chain(document)
    assert not edited.valid and edited.sequence == 0
    assert not verify_legacy_anchor(document, data).valid


def test_part11_trail_verifier_checks_counts_heads_and_genesis() -> None:
    trail = _document("part11_v1_trail.json")
    assert verify_legacy_part11_trail(trail).valid
    assert trail["chain"]["genesis_hash"] == LEGACY_COMPLIANCE_GENESIS_HASH

    counted = _document("part11_v1_trail.json")
    counted["record_count"] = 2
    result = verify_legacy_part11_trail(counted)
    assert not result.valid and result.code == "entry_count_deficit"

    headed = _document("part11_v1_trail.json")
    headed["head_hash"] = "sha256:" + "0" * 64
    result = verify_legacy_part11_trail(headed)
    assert not result.valid and result.code == "head_mismatch"

    current = _document("part11_v1_trail.json")
    current["version"] = 2
    assert not verify_legacy_part11_trail(current).valid
