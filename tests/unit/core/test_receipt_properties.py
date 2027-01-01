"""Property tests for the EvidenceRef and PolicyReceipt invariants.

Every value is random and synthetic. A failure names fields and reason codes
only, so the settings are quiet and assertions never compare whole records.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from hypothesis import Verbosity, given, settings
from hypothesis import strategies as st

from openmed.core.portable_bundle import MAX_SAFE_INTEGER
from openmed.core.schemas.evidence_ref import (
    EVIDENCE_DIGEST_ALGORITHMS,
    EvidenceRef,
)
from openmed.core.schemas.policy_receipt import (
    SIGNATURE_MISMATCH,
    VERIFIED,
    PolicyReceipt,
    ReceiptPolicy,
)

pytestmark = pytest.mark.fuzz

PROPERTY_SETTINGS = settings(deadline=None, verbosity=Verbosity.quiet)
MAPPING_FIELDS = ("count_bands", "counts", "digests", "flags", "labels")


def _matching(pattern: str) -> st.SearchStrategy[str]:
    return st.from_regex(pattern, fullmatch=True)


tokens = _matching(r"[a-z][a-z0-9_]{0,63}")
schema_ids = _matching(r"[a-z][a-z0-9_.-]{0,127}")
digests = st.builds(
    "{}:{}".format,
    st.sampled_from(EVIDENCE_DIGEST_ALGORITHMS),
    st.binary(min_size=32, max_size=32).map(bytes.hex),
)
media_types = _matching(
    r"[a-z0-9][a-z0-9!#$&^_.+-]{0,62}/[a-z0-9][a-z0-9!#$&^_.+-]{0,62}"
)
locators = _matching(r"[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}")


@st.composite
def text_locations(draw: st.DrawFn) -> dict[str, int]:
    start = draw(st.integers(0, MAX_SAFE_INTEGER - 1))
    return {"start": start, "end": draw(st.integers(start + 1, MAX_SAFE_INTEGER))}


def _evidence_refs(
    kind: str, locations: st.SearchStrategy[Any]
) -> st.SearchStrategy[EvidenceRef]:
    return st.builds(
        EvidenceRef,
        kind=st.just(kind),
        evidence_type=tokens,
        digest=digests,
        media_type=st.none() | media_types,
        evidence_schema=st.none() | schema_ids,
        locator=st.none() | locators,
        location=locations,
    )


evidence_refs = _evidence_refs("digest", st.none()) | _evidence_refs(
    "text_span", text_locations()
)

keys = _matching(r"[a-z][a-z0-9_]{0,63}(\.[A-Za-z0-9_]{1,64}){0,3}")
counts = st.integers(0, MAX_SAFE_INTEGER)
policies = st.builds(
    ReceiptPolicy,
    policy_id=schema_ids,
    version=st.none() | _matching(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}"),
    digest=st.none() | digests,
)
key_ids = _matching(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
# HMAC pads a short key with zero bytes, so every key here has the same length.
signing_keys = st.binary(min_size=32, max_size=32)


def _receipt_fields(min_counts: int = 0) -> st.SearchStrategy[dict[str, Any]]:
    return st.fixed_dictionaries(
        {
            "receipt_type": _matching(r"[a-z][a-z0-9_]{0,31}(\.[a-z0-9_]{1,31}){0,3}"),
            "decision": tokens,
            "source_schema": st.none() | schema_ids,
            "policy": st.none() | policies,
            "reason_codes": st.lists(tokens, max_size=5),
            "counts": st.dictionaries(keys, counts, min_size=min_counts, max_size=4),
            "count_bands": st.dictionaries(
                keys, _matching(r"[a-z0-9][a-z0-9_.+-]{0,63}"), max_size=4
            ),
            "digests": st.dictionaries(keys, digests, max_size=4),
            "labels": st.dictionaries(
                keys, _matching(r"[a-z0-9][a-z0-9_.:+-]{0,127}"), max_size=4
            ),
            "flags": st.dictionaries(keys, st.booleans(), max_size=4),
            "evidence": st.lists(evidence_refs, max_size=4),
            "issued_at": st.none()
            | st.datetimes().map(lambda at: at.isoformat(timespec="seconds") + "Z"),
        }
    )


receipts = _receipt_fields().map(lambda fields: PolicyReceipt(**fields))
signed_receipts = st.builds(
    lambda receipt, key, key_id: receipt.sign(key, key_id=key_id),
    receipts,
    signing_keys,
    key_ids,
)


@st.composite
def reordered_fields(draw: st.DrawFn) -> tuple[dict[str, Any], dict[str, Any]]:
    fields = draw(_receipt_fields())
    shuffled = dict(fields)
    for name in ("reason_codes", "evidence"):
        shuffled[name] = draw(st.permutations(fields[name]))
    for name in MAPPING_FIELDS:
        shuffled[name] = dict(draw(st.permutations(list(fields[name].items()))))
    return fields, shuffled


def _differing_fields(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    return sorted(
        name
        for name in left.keys() | right.keys()
        if name not in left or name not in right or left[name] != right[name]
    )


def _assert_same(left: Any, right: Any) -> None:
    fields = _differing_fields(left.to_dict(), right.to_dict())
    assert fields == []
    equal = left == right
    assert equal, "equal members, but the records differ"


@PROPERTY_SETTINGS
@given(ref=evidence_refs)
def test_evidence_ref_round_trips(ref: EvidenceRef) -> None:
    _assert_same(EvidenceRef.from_dict(ref.to_dict()), ref)
    _assert_same(EvidenceRef.from_json(ref.to_json()), ref)


@PROPERTY_SETTINGS
@given(receipt=receipts | signed_receipts)
def test_policy_receipt_round_trips(receipt: PolicyReceipt) -> None:
    _assert_same(PolicyReceipt.from_dict(receipt.to_dict()), receipt)
    _assert_same(PolicyReceipt.from_json(receipt.to_json()), receipt)


@PROPERTY_SETTINGS
@given(pair=reordered_fields())
def test_canonical_bytes_do_not_depend_on_input_order(
    pair: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    receipt, shuffled = (PolicyReceipt(**fields) for fields in pair)

    assert _differing_fields(receipt.to_dict(), shuffled.to_dict()) == []
    same_bytes = receipt.canonical_bytes() == shuffled.canonical_bytes()
    assert same_bytes, "canonical bytes depend on input order"
    same_digest = receipt.receipt_digest == shuffled.receipt_digest
    assert same_digest, "receipt_digest depends on input order"


@PROPERTY_SETTINGS
@given(receipt=receipts, key=signing_keys, key_id=key_ids)
def test_signing_verifies_and_keeps_the_receipt_digest(
    receipt: PolicyReceipt, key: bytes, key_id: str
) -> None:
    signed = receipt.sign(key, key_id=key_id)
    outcome = signed.verify(key, key_id=key_id)

    assert outcome.reason_code == VERIFIED
    assert outcome.valid
    assert _differing_fields(receipt.to_dict(), signed.to_dict()) == ["signature"]
    same_digest = (
        receipt.receipt_digest == signed.receipt_digest == outcome.receipt_digest
    )
    assert same_digest, "signing changed receipt_digest"


@PROPERTY_SETTINGS
@given(
    fields=_receipt_fields(min_counts=1),
    key=signing_keys,
    key_id=key_ids,
    data=st.data(),
)
def test_a_changed_count_fails_verification(
    fields: dict[str, Any], key: bytes, key_id: str, data: st.DataObject
) -> None:
    signed = PolicyReceipt(**fields).sign(key, key_id=key_id)
    payload = signed.to_dict()
    name = data.draw(st.sampled_from(sorted(payload["counts"])))
    count = payload["counts"][name]
    payload["counts"][name] = count - 1 if count else 1
    outcome = PolicyReceipt.from_dict(payload).verify(key)

    assert outcome.reason_code == SIGNATURE_MISMATCH
    assert not outcome.valid


@PROPERTY_SETTINGS
@given(
    receipt=receipts,
    key=signing_keys,
    key_id=key_ids,
    position=st.integers(0, 31),
    change=st.integers(1, 255),
)
def test_a_different_key_fails_verification(
    receipt: PolicyReceipt, key: bytes, key_id: str, position: int, change: int
) -> None:
    other_key = bytearray(key)
    other_key[position] ^= change
    outcome = receipt.sign(key, key_id=key_id).verify(bytes(other_key))

    assert outcome.reason_code == SIGNATURE_MISMATCH
    assert not outcome.valid
