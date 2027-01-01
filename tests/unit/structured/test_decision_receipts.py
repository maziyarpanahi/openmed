"""Policy receipts on fixed-option decision results (#5109).

Every result carries a value-free receipt that binds the decision to the
backend identity, calibration profile, model license digest and access policy
that produced it. All inputs here are synthetic.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator

from openmed.core.schemas.policy_receipt import PolicyReceipt, verify_policy_receipt
from openmed.structured.decision import (
    DECISION_RECEIPT_SOURCE_SCHEMA,
    DECISION_RECEIPT_TYPE,
    DECISION_RESULT_SCHEMA_VERSION,
    DEFAULT_CALIBRATION_ID,
    DEFAULT_CALIBRATION_PROFILE,
    DecisionAccessPolicy,
    DecisionBackendIdentity,
    DecisionBackendKind,
    DecisionBackendOutput,
    DecisionError,
    DecisionRequest,
    DecisionState,
    decide,
    decision_policy_receipt,
    decision_result_schema,
)

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

SECRET = b"synthetic-decision-receipt-key-5109"
INPUT_MARKER = "Synthetic marker ZX-5109 needs urgent review."
OPTIONS = ("urgent", "routine")
LICENSE_SHA256 = "ab" * 32
REVISION = "c" * 40


def _request(**overrides) -> DecisionRequest:
    payload = {
        "mode": "fixed_choice",
        "input_text": INPUT_MARKER,
        "options": list(OPTIONS),
    }
    payload.update(overrides)
    return DecisionRequest.from_dict(payload)


class _LicensedBackend:
    identity = DecisionBackendIdentity(
        backend_id="openmed.tests.licensed.v1",
        kind=DecisionBackendKind.ENCODER,
        runtime="python",
        model_id="openmed/synthetic-licensed",
        revision=REVISION,
        license_id="Apache-2.0",
        license_sha256=LICENSE_SHA256,
    )

    def score(self, request: DecisionRequest) -> DecisionBackendOutput:
        return DecisionBackendOutput(
            scores=(0.9, 0.1), calibration_id=request.calibration_id
        )


def test_every_result_carries_a_value_free_decision_receipt() -> None:
    result = decide(_request())
    payload = result.to_dict()
    receipt = payload["receipt"]

    Draft202012Validator(decision_result_schema()).validate(payload)
    assert payload["schema_version"] == DECISION_RESULT_SCHEMA_VERSION
    assert PolicyReceipt.from_dict(receipt) == result.receipt
    assert receipt["receipt_type"] == DECISION_RECEIPT_TYPE
    assert receipt["source_schema"] == DECISION_RECEIPT_SOURCE_SCHEMA
    assert receipt["decision"] == result.state.value == "success"
    assert receipt["issued_at"] is None
    assert receipt["signature"] is None
    assert receipt["counts"] == {"options": 2}
    assert receipt["flags"] == {
        "access_allowed": True,
        "autonomous_action": False,
        "review_required": True,
    }
    assert receipt["labels"]["schema_version"] == "1.0.0"
    assert receipt["labels"]["calibration_id"] == DEFAULT_CALIBRATION_ID
    assert receipt["policy"] == {
        "digest": DecisionAccessPolicy().policy_digest(),
        "policy_id": "default",
        "version": "1.0.0",
    }
    rendered = json.dumps(receipt)
    for value in (INPUT_MARKER, "ZX-5109", *OPTIONS, "0.9"):
        assert value not in rendered


def test_receipts_are_deterministic_and_verify_once_signed() -> None:
    first = decide(_request())
    second = decide(_request())

    assert first.receipt == second.receipt
    signed = first.receipt.sign(SECRET, key_id="decisions-test")
    assert verify_policy_receipt(signed, SECRET).valid
    assert verify_policy_receipt(first.receipt, SECRET).reason_code == (
        "receipt_unsigned"
    )
    attached = first.with_receipt(signed)
    assert attached.to_dict()["receipt"]["signature"]["key_id"] == "decisions-test"
    assert attached.to_unreceipted_dict() == first.to_unreceipted_dict()


def test_changing_the_calibration_profile_changes_the_profile_digest() -> None:
    stricter = replace(DEFAULT_CALIBRATION_PROFILE, minimum_confidence=0.8)
    baseline = decide(_request()).receipt
    changed = decide(
        _request(), calibration_profiles={DEFAULT_CALIBRATION_ID: stricter}
    ).receipt

    assert (
        changed.digests["calibration_profile"]
        != (baseline.digests["calibration_profile"])
    )
    assert changed.digests["backend"] == baseline.digests["backend"]
    assert changed.labels["calibration_version"] == stricter.version


def test_the_access_policy_and_license_digests_bind_what_produced_the_result() -> None:
    licensed = decide(_request(), backend=_LicensedBackend()).receipt
    narrowed = decide(
        _request(),
        policy=DecisionAccessPolicy(
            allowed_purposes=frozenset({"care_review", "quality"})
        ),
    ).receipt

    assert licensed.digests["license"] == f"sha256:{LICENSE_SHA256}"
    assert licensed.labels["backend_kind"] == "encoder"
    assert "license" not in decide(_request()).receipt.digests
    assert narrowed.policy.digest != decide(_request()).receipt.policy.digest
    assert narrowed.policy.digest == (
        DecisionAccessPolicy(
            allowed_purposes=frozenset({"quality", "care_review"})
        ).policy_digest()
    )


def test_denied_and_question_set_results_record_their_state_and_counts() -> None:
    denied = decide(
        _request(),
        policy=DecisionAccessPolicy(allowed_purposes=frozenset({"quality"})),
    )
    question_set = decide(
        {
            "mode": "question_set",
            "input_text": INPUT_MARKER,
            "questions": [
                {"question_id": "a", "mode": "fixed_choice", "options": ["x", "y"]},
                {"question_id": "b", "mode": "fixed_choice", "options": ["x", "y"]},
            ],
        }
    )

    assert denied.state is DecisionState.DENIED
    assert denied.receipt.decision == "denied"
    assert denied.receipt.flags["access_allowed"] is False
    assert "purpose_denied" in denied.receipt.reason_codes
    assert question_set.receipt.counts == {"options": 0, "questions": 2}
    assert question_set.receipt.labels["mode"] == "question_set"


def test_a_result_built_without_a_receipt_derives_one() -> None:
    result = decide(_request())
    rebuilt = replace(result, receipt=None)

    assert rebuilt.receipt is not None
    assert rebuilt.receipt.digests == result.receipt.digests
    # Only decide() knows the access policy, so only it records the digest.
    assert rebuilt.receipt.policy.digest is None
    assert rebuilt.receipt == decision_policy_receipt(result)


def test_a_receipt_for_another_result_is_refused() -> None:
    result = decide(_request())
    other = decide(
        _request(),
        policy=DecisionAccessPolicy(allowed_purposes=frozenset({"quality"})),
    )

    with pytest.raises(DecisionError, match="receipt"):
        result.with_receipt(other.receipt)
    with pytest.raises(DecisionError, match="receipt"):
        result.with_receipt(PolicyReceipt(receipt_type="other", decision="success"))
    with pytest.raises(DecisionError, match="digest"):
        decision_policy_receipt(result, access_policy_digest="sha256:short")


def test_receipt_builder_accepts_every_rendering() -> None:
    result = decide(_request())
    openai_like = {"model": "synthetic", "openmed": result.to_unreceipted_dict()}

    assert decision_policy_receipt(result.to_unreceipted_dict()) == (
        decision_policy_receipt(openai_like)
    )
    assert decision_policy_receipt(result.to_dict()).labels["schema_version"] == (
        DECISION_RESULT_SCHEMA_VERSION
    )
    assert decision_policy_receipt({}).decision == "unknown"
