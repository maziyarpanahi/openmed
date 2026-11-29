"""Tests for signed private-training round evidence (#2875)."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from openmed.compliance.assurance import private_round_evidence as pre
from openmed.core.key_provider import InMemoryKeyProvider, KeyState
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

PURPOSE = pre.PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE
ISSUED_AT = "2026-11-29T12:00:00Z"
MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(f"synthetic:{label}".encode()).hexdigest()


def _items(**outcomes: str) -> list[pre.RoundEvidenceItem]:
    return [
        pre.RoundEvidenceItem(
            component=component,
            digest=_digest(component),
            schema=f"openmed.synthetic.{component}.v1",
            outcome=outcomes.get(
                component, sorted(pre.COMPONENT_OUTCOMES[component])[0]
            ),
        )
        for component in pre.ROUND_EVIDENCE_COMPONENTS
    ]


def _accepted_items() -> list[pre.RoundEvidenceItem]:
    return _items(
        client_quorum="met", privacy_account="within_budget", test_results="passed"
    )


def _provider(key_id: str = "round-key-1", fill: int = 1) -> InMemoryKeyProvider:
    provider = InMemoryKeyProvider()
    provider.add_key(key_id, bytes([fill]) * 32, purpose=PURPOSE, state=KeyState.ACTIVE)
    return provider


def _signed(provider: InMemoryKeyProvider | None = None) -> pre.PrivateRoundEvidence:
    evidence = pre.build_private_round_evidence(
        _accepted_items(), round_index=3, issued_at=ISSUED_AT
    )
    return pre.sign_private_round_evidence(evidence, provider or _provider())


def test_complete_round_is_accepted_signed_and_verified() -> None:
    provider = _provider()
    evidence = _signed(provider)

    assert evidence.decision == pre.ACCEPTED
    assert evidence.reason_codes == ()
    assert [item.component for item in evidence.items] == list(
        pre.ROUND_EVIDENCE_COMPONENTS
    )
    assert evidence.signature is not None
    assert evidence.signature.key_id == "round-key-1"
    for candidate in (evidence, evidence.to_dict(), json.loads(evidence.to_json())):
        result = pre.verify_private_round_evidence(
            candidate, provider, expected_manifest_digest=_digest("round_manifest")
        )
        assert result
        assert result.reason_code == pre.VERIFIED


def test_evidence_is_deterministic_and_order_independent() -> None:
    forward = pre.build_private_round_evidence(
        _accepted_items(), round_index=3, issued_at=ISSUED_AT
    )
    backward = pre.build_private_round_evidence(
        list(reversed(_accepted_items())), round_index=3, issued_at=ISSUED_AT
    )

    assert forward.to_json() == backward.to_json()
    assert forward.evidence_digest == backward.evidence_digest
    provider = _provider()
    assert (
        pre.sign_private_round_evidence(forward, provider).to_json()
        == pre.sign_private_round_evidence(backward, provider).to_json()
    )


@pytest.mark.parametrize(
    ("outcomes", "reasons"),
    [
        ({"client_quorum": "not_met"}, ("quorum_not_met",)),
        ({"privacy_account": "exceeded"}, ("privacy_budget_exceeded",)),
        ({"test_results": "failed"}, ("tests_failed",)),
        (
            {"client_quorum": "not_met", "test_results": "failed"},
            ("quorum_not_met", "tests_failed"),
        ),
    ],
)
def test_failing_outcomes_reject_the_round(
    outcomes: dict[str, str], reasons: tuple[str, ...]
) -> None:
    base = {"client_quorum": "met", "privacy_account": "within_budget"}
    base["test_results"] = "passed"
    base.update(outcomes)

    evidence = pre.build_private_round_evidence(
        _items(**base), round_index=0, issued_at=ISSUED_AT
    )

    assert evidence.decision == pre.REJECTED
    assert evidence.reason_codes == reasons


def test_incomplete_or_duplicated_components_are_refused() -> None:
    with pytest.raises(pre.PrivateRoundEvidenceError) as missing:
        pre.build_private_round_evidence(
            _accepted_items()[:-1], round_index=0, issued_at=ISSUED_AT
        )
    assert missing.value.reason_code == "component_missing"
    with pytest.raises(pre.PrivateRoundEvidenceError) as duplicate:
        pre.build_private_round_evidence(
            _accepted_items() + _accepted_items()[:1],
            round_index=0,
            issued_at=ISSUED_AT,
        )
    assert duplicate.value.reason_code == "component_duplicate"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("component", "site_metrics", "component_unknown"),
        ("digest", "not-a-digest", "digest_invalid"),
        ("schema", "/placeholder/path", "schema_invalid"),
        ("outcome", "passed", "outcome_invalid"),
    ],
)
def test_items_are_validated_without_echoing_values(
    field: str, value: str, reason: str
) -> None:
    arguments = {
        "component": pre.CLIENT_QUORUM,
        "digest": _digest("quorum"),
        "schema": "openmed.synthetic.quorum.v1",
        "outcome": "met",
    }
    arguments[field] = value

    with pytest.raises(pre.PrivateRoundEvidenceError) as caught:
        pre.RoundEvidenceItem(**arguments)

    assert caught.value.reason_code == reason
    assert value not in str(caught.value)


def test_tampered_entry_fails_verification() -> None:
    provider = _provider()
    payload = _signed(provider).to_dict()
    payload["items"][3]["digest"] = _digest("other_commitment")

    result = pre.verify_private_round_evidence(payload, provider)

    assert not result
    assert result.reason_code == pre.SIGNATURE_MISMATCH


def test_tampered_decision_is_refused_as_invalid() -> None:
    provider = _provider()
    payload = _signed(provider).to_dict()
    payload["decision"] = pre.REJECTED

    assert (
        pre.verify_private_round_evidence(payload, provider).reason_code
        == pre.EVIDENCE_INVALID
    )


@pytest.mark.parametrize(
    ("state", "reason"),
    [(KeyState.REVOKED, pre.KEY_REVOKED), (KeyState.RETIRED, pre.KEY_RETIRED)],
)
def test_revoked_and_retired_keys_fail_verification(
    state: KeyState, reason: str
) -> None:
    provider = _provider()
    evidence = _signed(provider)
    provider.set_state("round-key-1", state, purpose=PURPOSE)

    result = pre.verify_private_round_evidence(evidence, provider)

    assert result.reason_code == reason
    assert result.key_id == "round-key-1"


def test_rotation_keeps_earlier_evidence_verifiable() -> None:
    provider = _provider()
    earlier = _signed(provider)
    provider.rotate("round-key-2", bytes([2]) * 32, purpose=PURPOSE)
    later = _signed(provider)

    assert later.signature is not None
    assert later.signature.key_id == "round-key-2"
    assert pre.verify_private_round_evidence(earlier, provider).valid
    assert pre.verify_private_round_evidence(later, provider).valid
    provider.set_state("round-key-1", KeyState.REVOKED, purpose=PURPOSE)
    assert (
        pre.verify_private_round_evidence(earlier, provider).reason_code
        == pre.KEY_REVOKED
    )
    assert pre.verify_private_round_evidence(later, provider).valid


def test_unknown_key_and_wrong_material_fail() -> None:
    evidence = _signed(_provider())

    unknown = pre.verify_private_round_evidence(
        evidence, _provider(key_id="round-key-9")
    )
    assert unknown.reason_code == pre.KEY_UNAVAILABLE
    wrong = pre.verify_private_round_evidence(evidence, _provider(fill=7))
    assert wrong.reason_code == pre.SIGNATURE_MISMATCH


def test_wrong_manifest_digest_fails() -> None:
    provider = _provider()

    result = pre.verify_private_round_evidence(
        _signed(provider), provider, expected_manifest_digest=_digest("other_manifest")
    )

    assert result.reason_code == pre.MANIFEST_MISMATCH


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda payload: payload.update(signature=None), pre.EVIDENCE_UNSIGNED),
        (
            lambda payload: payload["signature"].update(algorithm="HMAC-SHA1"),
            pre.SIGNATURE_ALGORITHM_UNSUPPORTED,
        ),
        (lambda payload: payload["items"].reverse(), pre.EVIDENCE_INVALID),
        (lambda payload: payload.update(round_index=-1), pre.EVIDENCE_INVALID),
        (lambda payload: payload.update(extra=1), pre.EVIDENCE_INVALID),
    ],
)
def test_verification_reason_codes(mutate, reason: str) -> None:
    provider = _provider()
    payload = _signed(provider).to_dict()
    mutate(payload)

    assert pre.verify_private_round_evidence(payload, provider).reason_code == reason


def test_signing_needs_a_caller_supplied_active_key() -> None:
    evidence = pre.build_private_round_evidence(
        _accepted_items(), round_index=0, issued_at=ISSUED_AT
    )
    with pytest.raises(pre.PrivateRoundEvidenceError) as empty:
        pre.sign_private_round_evidence(evidence, InMemoryKeyProvider())
    assert empty.value.reason_code == "signing_key_unavailable"

    provider = _provider()
    provider.set_state("round-key-1", KeyState.DECRYPT_ONLY, purpose=PURPOSE)
    with pytest.raises(pre.PrivateRoundEvidenceError):
        pre.sign_private_round_evidence(evidence, provider)
    with pytest.raises(pre.PrivateRoundEvidenceError):
        pre.sign_private_round_evidence(evidence, object())  # type: ignore[arg-type]


def test_evidence_is_value_free() -> None:
    evidence = _signed()
    text = evidence.to_json()

    assert all(marker not in text for marker in MARKERS)
    assert all(f'"{case.field}"' not in text for case in FORBIDDEN_FIELD_CASES)
    for case in FORBIDDEN_FIELD_CASES:
        payload = copy.deepcopy(evidence.to_dict())
        payload[case.field] = case.value
        with pytest.raises(pre.PrivateRoundEvidenceError) as caught:
            pre.PrivateRoundEvidence.from_dict(payload)
        assert caught.value.reason_code == "field_unknown"
        assert all(marker not in str(caught.value) for marker in MARKERS)
        item_payload = copy.deepcopy(evidence.to_dict())
        item_payload["items"][0][case.field] = case.value
        assert (
            pre.verify_private_round_evidence(item_payload, _provider()).reason_code
            == pre.EVIDENCE_INVALID
        )
