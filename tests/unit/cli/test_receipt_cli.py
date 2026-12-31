"""Offline unit tests for ``openmed receipt verify``."""

from __future__ import annotations

import json
from pathlib import Path

from openmed.cli import main_module
from openmed.core.schemas.policy_receipt import PolicyReceipt

KEY_BYTES = b"synthetic-test-hmac-key-01234567"
WRONG_KEY_BYTES = b"different-test-hmac-key-98765432"


def _write_key(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _signed_receipt() -> PolicyReceipt:
    return PolicyReceipt(
        receipt_type="private_learning.round_outcome",
        decision="accepted",
        counts={"accepted_updates": 5},
    ).sign(KEY_BYTES, key_id="site-key-1")


def test_receipt_verify_valid_with_json_envelope(tmp_path: Path, capsys) -> None:
    signed = _signed_receipt()
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(signed.to_json(), encoding="utf-8")
    key_path = _write_key(tmp_path / "hmac.key", KEY_BYTES + b"\n")

    code = main_module.main(
        [
            "receipt",
            "verify",
            str(receipt_path),
            "--key-file",
            str(key_path),
            "--key-id",
            "site-key-1",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    envelope = json.loads(captured.out)
    assert envelope["ok"] is True
    assert envelope["command"] == "receipt verify"
    data = envelope["data"]
    assert data == {
        "valid": True,
        "reason_code": "verified",
        "key_id": "site-key-1",
        "receipt_digest": signed.receipt_digest,
    }
    assert KEY_BYTES.decode("ascii") not in captured.out
    assert signed.signature is not None
    assert signed.signature.value not in captured.out


def test_receipt_verify_negative_outcomes_exit_1(tmp_path: Path, capsys) -> None:
    signed = _signed_receipt()
    key_path = _write_key(tmp_path / "hmac.key", KEY_BYTES)
    wrong_key_path = _write_key(tmp_path / "wrong.key", WRONG_KEY_BYTES)

    tampered = signed.to_dict()
    tampered["counts"]["accepted_updates"] = 999
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    unsigned = PolicyReceipt(
        receipt_type="private_learning.round_outcome",
        decision="accepted",
    )
    unsigned_path = tmp_path / "unsigned.json"
    unsigned_path.write_text(unsigned.to_json(), encoding="utf-8")

    valid_path = tmp_path / "valid.json"
    valid_path.write_text(signed.to_json(), encoding="utf-8")

    cases = [
        (tampered_path, key_path, None, "signature_mismatch"),
        (valid_path, wrong_key_path, None, "signature_mismatch"),
        (valid_path, key_path, "other-key", "signature_key_mismatch"),
        (unsigned_path, key_path, None, "receipt_unsigned"),
    ]
    for r_path, k_path, k_id, expected_reason in cases:
        argv = ["receipt", "verify", str(r_path), "--key-file", str(k_path), "--json"]
        if k_id is not None:
            argv.extend(["--key-id", k_id])
        code = main_module.main(argv)
        out = capsys.readouterr().out
        envelope = json.loads(out)
        assert code == 1
        assert envelope["ok"] is True
        assert envelope["command"] == "receipt verify"
        assert envelope["data"]["valid"] is False
        assert envelope["data"]["reason_code"] == expected_reason


def test_receipt_verify_missing_file_or_empty_key_exits_2(
    tmp_path: Path, capsys
) -> None:
    signed = _signed_receipt()
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(signed.to_json(), encoding="utf-8")
    key_path = _write_key(tmp_path / "hmac.key", KEY_BYTES)
    empty_key = _write_key(tmp_path / "empty.key", b"\n")

    missing_receipt = tmp_path / "does-not-exist.json"
    code_missing = main_module.main(
        [
            "receipt",
            "verify",
            str(missing_receipt),
            "--key-file",
            str(key_path),
            "--json",
        ]
    )
    capsys.readouterr()
    assert code_missing == 2

    code_empty = main_module.main(
        ["receipt", "verify", str(valid_path), "--key-file", str(empty_key), "--json"]
    )
    capsys.readouterr()
    assert code_empty == 2
