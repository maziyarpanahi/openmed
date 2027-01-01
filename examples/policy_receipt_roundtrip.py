"""Build, sign, verify, and detect tampering on a synthetic PolicyReceipt.

Run from the repository root: python -m examples.policy_receipt_roundtrip
"""

from __future__ import annotations

import json
import secrets
from dataclasses import replace
from typing import Any

from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.policy_receipt import (
    PolicyReceipt,
    ReceiptPolicy,
    sign_policy_receipt,
    verify_policy_receipt,
)

KEY_ID = "example-key"


def build_receipt() -> PolicyReceipt:
    """Construct an unsigned synthetic policy receipt with one EvidenceRef."""
    evidence = EvidenceRef.for_bytes(
        "synthetic_artifact",
        b"synthetic-offline-policy-receipt-payload",
        media_type="text/plain",
    )
    return PolicyReceipt(
        receipt_type="deidentification",
        decision="accepted",
        policy=ReceiptPolicy(policy_id="hipaa_safe_harbor", version="1.0.0"),
        reason_codes=("safe_harbor_applied",),
        counts={"documents": 1, "redacted_spans": 2},
        evidence=(evidence,),
    )


def main() -> dict[str, Any]:
    """Run the sign-and-verify roundtrip and print verification outcomes."""
    key = secrets.token_bytes(32)
    unsigned = build_receipt()
    signed = sign_policy_receipt(unsigned, key, key_id=KEY_ID)

    valid_outcome = verify_policy_receipt(signed, key, key_id=KEY_ID)
    tampered = replace(signed, counts={"documents": 1, "redacted_spans": 99})
    tampered_outcome = verify_policy_receipt(tampered, key, key_id=KEY_ID)
    wrong_key_outcome = verify_policy_receipt(signed, key, key_id="wrong-key")
    unsigned_outcome = verify_policy_receipt(unsigned, key, key_id=KEY_ID)

    summary = {
        "receipt_digest": valid_outcome.receipt_digest,
        "signed_receipt": json.loads(signed.to_json()),
        "outcomes": {
            "signed": valid_outcome.reason_code,
            "tampered": tampered_outcome.reason_code,
            "wrong_key_id": wrong_key_outcome.reason_code,
            "unsigned": unsigned_outcome.reason_code,
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
