"""Build and sign a synthetic policy receipt, then show how verification fails.

Run from the repository root: python examples/policy_receipt_roundtrip.py

The HMAC key is generated for this run and never printed. The evidence is a
fabricated byte string, and only its digest appears in the receipt. The script
reads no file and opens no socket.
"""

from __future__ import annotations

import secrets
from dataclasses import replace

from openmed.core.schemas import EvidenceRef, PolicyReceipt, verify_policy_receipt

KEY_ID = "example-key"
OTHER_KEY_ID = "retired-key"
SYNTHETIC_EVIDENCE = b"synthetic evidence for the policy receipt example"


def build_receipt() -> PolicyReceipt:
    """Build an unsigned receipt from synthetic values."""
    return PolicyReceipt(
        receipt_type="example.batch_redaction",
        decision="accepted",
        reason_codes=("policy_satisfied",),
        counts={"documents": 3, "spans_redacted": 12},
        evidence=(
            EvidenceRef.for_bytes(
                "example_manifest",
                SYNTHETIC_EVIDENCE,
                media_type="application/octet-stream",
            ),
        ),
    )


def main() -> dict[str, str]:
    """Print a signed receipt and return the reason code of each check."""
    key = secrets.token_bytes(32)
    receipt = build_receipt()
    signed = receipt.sign(key, key_id=KEY_ID)
    # The signature stays the same, so it no longer matches the changed count.
    tampered = replace(signed, counts={**signed.counts, "spans_redacted": 11})

    print(signed.to_json())
    print(f"receipt_digest: {signed.receipt_digest}")

    results = {
        "signed receipt": verify_policy_receipt(signed.to_json(), key, key_id=KEY_ID),
        "changed count": verify_policy_receipt(tampered.to_json(), key, key_id=KEY_ID),
        "wrong key_id": verify_policy_receipt(
            signed.to_json(), key, key_id=OTHER_KEY_ID
        ),
        "unsigned copy": verify_policy_receipt(
            signed.unsigned().to_json(), key, key_id=KEY_ID
        ),
    }
    outcomes = {name: result.reason_code for name, result in results.items()}
    for name, reason_code in outcomes.items():
        print(f"{name}: {reason_code}")
    return outcomes


if __name__ == "__main__":
    main()
