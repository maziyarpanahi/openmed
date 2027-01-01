"""Recompute the synthetic keyed text-hash vectors.

Failures name the vector id only, never its key, surface or digest.
"""

import hashlib
import hmac
import json
import unicodedata
from pathlib import Path

import pytest

from openmed.core.schemas.span import hmac_text_hash

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures/core/keyed_text_hash_v1.json"
)
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
KEY_BYTES = {item["id"]: bytes.fromhex(item["hex"]) for item in FIXTURE["keys"]}
# Text keys are passed as text, all other keys as bytes.
KEYS = {i["id"]: i.get("utf8", KEY_BYTES[i["id"]]) for i in FIXTURE["keys"]}
VECTORS = FIXTURE["vectors"]
NEGATIVE_VECTORS = FIXTURE["negative_vectors"]


def _ids(vectors):
    return [vector["id"] for vector in vectors]


def _check(matches: bool, vector_id: str, what: str) -> None:
    # pytrace=False keeps keys, surfaces and digests out of the report.
    if not matches:
        pytest.fail(f"text-hash vector {vector_id}: {what} mismatch", pytrace=False)


def _hash_or_error_name(surface, key) -> str:
    # An uncaught error would print the key among the traceback arguments.
    try:
        return hmac_text_hash(surface, key)
    except Exception as error:
        return type(error).__name__


def test_fixture_is_synthetic_and_marked_test_only():
    assert FIXTURE["synthetic"] is True
    assert FIXTURE["version"] == 1
    items = FIXTURE["keys"] + VECTORS + NEGATIVE_VECTORS
    assert len(_ids(items)) == len(set(_ids(items)))
    for item in items:
        _check(item["test_only"] is True, item["id"], "test-only marker")
    for key_id, key in KEYS.items():
        if isinstance(key, str):
            _check(key.encode("utf-8") == KEY_BYTES[key_id], key_id, "key hex")


@pytest.mark.parametrize("vector", VECTORS, ids=_ids(VECTORS))
def test_text_hashes_recompute(vector):
    vector_id, key_id = vector["id"], vector["key_id"]
    payload = bytes.fromhex(vector["surface_hex"])
    surface = vector.get("surface", payload)
    if isinstance(surface, str):
        _check(surface.encode("utf-8") == payload, vector_id, "surface hex")
    digest = hmac.new(KEY_BYTES[key_id], payload, hashlib.sha256).hexdigest()
    expected = vector["text_hash"]
    _check(f"hmac-sha256:{digest}" == expected, vector_id, "digest")
    actual = _hash_or_error_name(surface, KEYS[key_id])
    _check(actual == expected, vector_id, "hmac_text_hash")
    by_bytes = _hash_or_error_name(payload, KEY_BYTES[key_id])
    _check(by_bytes == expected, vector_id, "bytes input")


@pytest.mark.parametrize("vector", NEGATIVE_VECTORS, ids=_ids(NEGATIVE_VECTORS))
def test_invalid_inputs_raise_the_expected_error(vector):
    if "key_hex" in vector:
        key = bytes.fromhex(vector["key_hex"])
    else:
        key = KEYS[vector["key_id"]] if "key_id" in vector else vector["key"]
    actual = _hash_or_error_name(vector["surface"], key)
    _check(actual == vector["error"], vector["id"], "error class")


def test_nfc_and_nfd_surfaces_stay_distinct():
    vectors = {vector["id"]: vector for vector in VECTORS}
    nfc, nfd = vectors["accented-nfc"], vectors["accented-nfd"]
    composed = unicodedata.normalize("NFC", nfd["surface"])
    _check(nfc["surface"] == composed != nfd["surface"], nfd["id"], "surface")
    _check(nfc["key_id"] == nfd["key_id"], nfd["id"], "key id")
    _check(nfc["text_hash"] != nfd["text_hash"], nfd["id"], "distinct hash")
