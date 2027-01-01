"""Smoke tests for the policy receipt round-trip example."""

from __future__ import annotations

import json

from examples import policy_receipt_roundtrip as example
from openmed.core.schemas import PolicyReceipt


def test_example_prints_the_four_verification_outcomes(capsys) -> None:
    outcomes = example.main()
    lines = capsys.readouterr().out.splitlines()

    assert outcomes == {
        "signed receipt": "verified",
        "changed count": "signature_mismatch",
        "wrong key_id": "signature_key_mismatch",
        "unsigned copy": "receipt_unsigned",
    }
    receipt = PolicyReceipt.from_json(lines[0])
    assert receipt.is_signed
    assert lines[1] == f"receipt_digest: {receipt.receipt_digest}"
    assert lines[2:] == [f"{name}: {code}" for name, code in outcomes.items()]


def test_example_prints_no_key_or_evidence_content(capsys, monkeypatch) -> None:
    key = bytes(range(32))
    monkeypatch.setattr(example.secrets, "token_bytes", lambda _size: key)

    example.main()
    output = capsys.readouterr().out

    assert key.hex() not in output
    assert repr(key) not in output
    assert example.SYNTHETIC_EVIDENCE.decode() not in output
    (evidence,) = json.loads(output.splitlines()[0])["evidence"]
    assert evidence["digest"] == example.build_receipt().evidence[0].digest
