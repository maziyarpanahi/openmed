"""Tests for compliance events recorded on the core tamper-evident audit chain."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import openmed.compliance as compliance
from openmed.compliance import AuditSink, CoreAuditSink
from openmed.core.audit import stable_hash
from openmed.core.audit_chain import AuditChain, AuditEventEntry, verify_chain
from openmed.core.audit_chain_legacy import (
    LEGACY_COMPLIANCE_GENESIS_HASH,
    verify_legacy_compliance_chain,
)
from openmed.core.audit_events import AuditEventError

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "audit_chain"
SUBJECT = stable_hash(["synthetic-subject"])
CANARY = "Synthetic Canary Person"


def _export(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "subject_ref": SUBJECT,
        "identifier_count": 2,
        "entry_count": 1,
        "categories": ["PERSON"],
        "text_hashes": ["hmac-sha256:" + "a" * 64],
        "audit_references": ["run-synthetic-01"],
    }
    payload.update(overrides)
    return payload


def _erasure() -> dict[str, object]:
    return {
        "subject_ref": SUBJECT,
        "erasable_count": 1,
        "text_hashes": ["hmac-sha256:" + "a" * 64],
        "destructive": False,
    }


def test_core_sink_events_form_one_chain() -> None:
    chain = AuditChain()
    sink = CoreAuditSink(chain)

    first = sink.append("dsar.export", _export())
    second = sink.append("dsar.erasure_preview", _erasure())

    assert isinstance(first, AuditEventEntry)
    assert (first.sequence, second.sequence) == (0, 1)
    assert CoreAuditSink.GENESIS_HASH == AuditChain.GENESIS_HASH
    assert first.previous_hash == AuditChain.GENESIS_HASH
    assert second.previous_hash == first.entry_hash
    assert first.record_hash == first.entry_hash
    assert sink.records == (first, second)
    assert sink.verify()
    assert verify_chain(chain.to_dict()).valid


def test_core_sink_is_an_audit_sink_and_rejects_foreign_chains() -> None:
    def use_sink(sink: AuditSink) -> AuditEventEntry:
        return sink.append("dsar.erasure_preview", _erasure())

    sink = CoreAuditSink()
    assert isinstance(sink, AuditSink)
    assert use_sink(sink).sequence == 0
    with pytest.raises(TypeError):
        CoreAuditSink(object())  # type: ignore[arg-type]


def test_core_sink_rejects_free_text_before_hashing() -> None:
    chain = AuditChain()
    sink = CoreAuditSink(chain)
    sink.append("dsar.export", _export())
    head = chain.head_hash

    bad_payloads = [
        _export(note=CANARY),  # unlisted field
        _export(audit_references=[CANARY]),  # free text in a label list
        _export(subject_ref=CANARY),  # not a digest
        _export(entry_count=-1),
    ]
    for payload in bad_payloads:
        with pytest.raises(AuditEventError) as error:
            sink.append("dsar.export", payload)
        assert CANARY not in str(error.value)
    with pytest.raises(AuditEventError) as error:
        sink.append("free.form", {"meta": "value"})
    assert error.value.reason == "event_type_unregistered"

    assert chain.head_hash == head and len(chain.entries) == 1
    assert CANARY not in chain.to_json()


def test_tampering_with_a_sink_event_fails_verification() -> None:
    sink = CoreAuditSink()
    sink.append("dsar.export", _export())
    sink.append("dsar.erasure_preview", _erasure())

    object.__setattr__(sink.records[0], "payload", {"entry_count": 9})
    assert sink.verify() is False
    result = sink.chain.verify()
    assert (result.code, result.sequence) == ("entry_hash_mismatch", 0)


def test_to_payload_is_the_core_chain_document() -> None:
    sink = CoreAuditSink()
    sink.append("dsar.erasure_preview", _erasure())

    payload = sink.to_payload()
    assert payload == sink.chain.to_dict()
    assert payload["version"] == 3
    assert payload["entries"][0]["kind"] == "event"
    assert AuditChain.from_json(json.dumps(payload)).verify().valid


def test_hash_chain_audit_log_is_removed() -> None:
    assert not hasattr(compliance, "HashChainAuditLog")
    assert "HashChainAuditLog" not in compliance.__all__
    with pytest.raises(ImportError):
        from openmed.compliance.audit_chain import HashChainAuditLog  # noqa: F401


def test_legacy_compliance_payload_still_verifies_read_only() -> None:
    payload = json.loads((FIXTURES / "legacy_compliance_chain.json").read_text())

    assert payload["genesis_hash"] == LEGACY_COMPLIANCE_GENESIS_HASH
    result = verify_legacy_compliance_chain(payload)
    assert result.valid and result.checked_entries == 2


@pytest.mark.parametrize(
    ("mutate", "code", "sequence"),
    [
        (
            lambda p: p["records"][1]["payload"].update(erasable_count=9),
            "entry_hash_mismatch",
            1,
        ),
        (lambda p: p["records"].reverse(), "sequence_reordered", 0),
        (lambda p: p["records"].pop(0), "sequence_gap", 0),
        (lambda p: p.update(genesis_hash="sha256:" + "0" * 64), "chain_invalid", None),
    ],
    ids=["mutated", "reordered", "deleted", "foreign-genesis"],
)
def test_tampered_legacy_payload_fails_at_its_sequence(mutate, code, sequence) -> None:
    payload = json.loads((FIXTURES / "legacy_compliance_chain.json").read_text())
    mutate(payload)

    result = verify_legacy_compliance_chain(payload)

    assert not result.valid
    assert (result.code, result.sequence) == (code, sequence)
    assert "run-synthetic-01" not in result.reason


def test_internal_ledgers_keep_their_own_record_chain() -> None:
    import warnings

    from openmed.compliance.governance.contribution_ledger import ContributionLedger

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ledger = ContributionLedger("fed-synthetic-01", b"k" * 32)
    assert len(ledger) == 0
