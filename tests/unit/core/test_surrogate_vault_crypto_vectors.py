"""Pin the AES-SIV surrogate mapping envelope with synthetic golden vectors.

``encrypt_mapping`` is deterministic by design, so a change to canonical JSON,
key derivation or associated data would make previously stored mappings
unreadable. These vectors catch that: every positive case must reproduce its
envelope byte for byte, and each negative case must fail closed with the
documented error.

Failures name the vector id only, never a key, mapping value or ciphertext.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

pytest.importorskip("cryptography")

from openmed.core.surrogate_vault_crypto import (  # noqa: E402
    SurrogateVaultCrypto,
    SurrogateVaultKeyError,
    SurrogateVaultPayloadError,
    decrypt_mapping,
    encrypt_mapping,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures/parity/surrogate_vault_crypto_v1.json"
)
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
KEYS = {item["id"]: bytes.fromhex(item["hex"]) for item in FIXTURE["keys"]}
VECTORS = FIXTURE["vectors"]
IDS = [vector["id"] for vector in VECTORS]
# A vector with entries, so a flipped byte or a wrong key has something to protect.
SAMPLE = next(vector for vector in VECTORS if vector["id"] == "two_entries")


def _check(matches: bool, vector_id: str, what: str) -> None:
    # pytrace=False keeps keys, mapping values and ciphertext out of the report.
    if not matches:
        pytest.fail(
            f"surrogate vault vector {vector_id}: {what} mismatch", pytrace=False
        )


def test_fixture_is_synthetic_and_uses_valid_keys() -> None:
    assert FIXTURE["synthetic_only"] is True
    assert len(KEYS) >= 2
    assert len(VECTORS) >= 8
    assert len(set(IDS)) == len(IDS)
    for vector in VECTORS:
        assert vector["key_id"] in KEYS, vector["id"]
        for surrogate, value in vector["mapping"].items():
            # Placeholders only: nothing in the fixture may look like real data.
            assert surrogate.startswith("<SURROGATE_"), vector["id"]
            assert value.startswith("<SYNTHETIC"), vector["id"]


@pytest.mark.parametrize("vector", VECTORS, ids=IDS)
def test_encryption_matches_the_pinned_envelope_byte_for_byte(vector) -> None:
    key = KEYS[vector["key_id"]]

    encrypted = encrypt_mapping(vector["mapping"], key)

    _check(encrypted == vector["envelope"].encode("ascii"), vector["id"], "envelope")


@pytest.mark.parametrize("vector", VECTORS, ids=IDS)
def test_pinned_envelope_decrypts_to_its_mapping(vector) -> None:
    key = KEYS[vector["key_id"]]

    decrypted = decrypt_mapping(vector["envelope"], key)

    _check(decrypted == vector["mapping"], vector["id"], "mapping")


def test_entry_order_does_not_change_the_envelope() -> None:
    key = KEYS[SAMPLE["key_id"]]
    reordered = dict(reversed(tuple(SAMPLE["mapping"].items())))

    encrypted = encrypt_mapping(reordered, key)

    _check(
        encrypted == SAMPLE["envelope"].encode("ascii"),
        SAMPLE["id"],
        "reordered envelope",
    )


def test_the_same_mapping_under_another_key_has_another_envelope() -> None:
    other = next(
        vector for vector in VECTORS if vector["id"] == "same_mapping_other_key"
    )

    assert other["mapping"] == SAMPLE["mapping"]
    assert other["key_id"] != SAMPLE["key_id"]
    assert other["envelope"] != SAMPLE["envelope"]


def test_flipped_ciphertext_byte_fails_authentication() -> None:
    envelope = json.loads(SAMPLE["envelope"])
    ciphertext = bytearray(base64.b64decode(envelope["ciphertext"]))
    ciphertext[-1] ^= 1
    envelope["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")

    with pytest.raises(SurrogateVaultPayloadError, match="authentication") as raised:
        SurrogateVaultCrypto(KEYS[SAMPLE["key_id"]]).decrypt(json.dumps(envelope))

    assert all(value not in str(raised.value) for value in SAMPLE["mapping"].values())


def test_wrong_key_fails_authentication() -> None:
    wrong_key = next(key for key_id, key in KEYS.items() if key_id != SAMPLE["key_id"])

    with pytest.raises(SurrogateVaultPayloadError, match="authentication") as raised:
        SurrogateVaultCrypto(wrong_key).decrypt(SAMPLE["envelope"])

    assert all(value not in str(raised.value) for value in SAMPLE["mapping"].values())


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda envelope: envelope.update(extra="field"), id="extra_field"),
        pytest.param(
            lambda envelope: envelope.pop("ciphertext"), id="missing_ciphertext"
        ),
        pytest.param(
            lambda envelope: envelope.update(schema_version=2), id="schema_version"
        ),
        pytest.param(
            lambda envelope: envelope.update(encryption_scheme="AES-128-SIV"),
            id="encryption_scheme",
        ),
    ],
)
def test_altered_envelope_is_rejected(mutate) -> None:
    envelope = json.loads(SAMPLE["envelope"])
    mutate(envelope)

    with pytest.raises(SurrogateVaultPayloadError):
        SurrogateVaultCrypto(KEYS[SAMPLE["key_id"]]).decrypt(json.dumps(envelope))


@pytest.mark.parametrize("length", [0, 16, 31, 33, 64])
def test_key_of_the_wrong_length_is_rejected(length: int) -> None:
    with pytest.raises(SurrogateVaultKeyError):
        encrypt_mapping(SAMPLE["mapping"], bytes(length))
