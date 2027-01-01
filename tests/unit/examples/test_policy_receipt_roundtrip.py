"""Smoke tests for examples/policy_receipt_roundtrip.py."""

from __future__ import annotations

import json

from examples import policy_receipt_roundtrip as example


def test_policy_receipt_roundtrip_example_outcomes(capsys) -> None:
    result = example.main()
    printed = json.loads(capsys.readouterr().out)

    assert printed == result
    assert result["receipt_digest"].startswith("sha256:")
    outcomes = result["outcomes"]
    assert outcomes["signed"] == "verified"
    assert outcomes["tampered"] == "signature_mismatch"
    assert outcomes["wrong_key_id"] == "signature_key_mismatch"
    assert outcomes["unsigned"] == "receipt_unsigned"
