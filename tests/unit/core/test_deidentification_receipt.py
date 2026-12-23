"""Policy receipts on Python de-identification results (#5107)."""

from __future__ import annotations

import copy
import json
import pickle
from datetime import datetime
from unittest.mock import patch

import pytest

from openmed.core.deidentification_receipt import (
    DEIDENTIFICATION_RECEIPT_TYPE,
    DEIDENTIFICATION_RESULT_SCHEMA,
    LOCAL_MODEL_LABEL,
    PII_EXTRACTION_RECEIPT_TYPE,
    build_deidentification_receipt,
    build_pii_extraction_receipt,
    content_digest_hasher,
    receipt_content_digest,
    receipt_model_label,
    receipt_policy,
    refresh_deidentification_receipt,
    reissue_deidentification_receipt,
)
from openmed.core.errors import ConfigurationError
from openmed.core.pii import DeidentificationResult, PIIEntity, deidentify
from openmed.core.schemas import PolicyReceipt, verify_policy_receipt
from openmed.core.schemas.span import load_schema
from openmed.processing.outputs import EntityPrediction, PredictionResult

NAME = "Quorra Synthfield"
PHONE = "555-0142"
DATE = "2026-03-14"
TEXT = f"Patient {NAME} called {PHONE} on {DATE} for review."
SENTINELS = (NAME, "Quorra", "Synthfield", PHONE, DATE)
KEY = b"synthetic-receipt-key-0123456789abcdef"
OTHER_KEY = b"synthetic-receipt-key-fedcba9876543210"
MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
METHODS = ("mask", "replace", "hash", "shift_dates", "format_preserve")


def _prediction(*_args, **_kwargs) -> PredictionResult:
    return PredictionResult(
        text=TEXT,
        entities=[
            EntityPrediction(text=NAME, label="NAME", start=8, end=25, confidence=0.97),
            EntityPrediction(
                text=PHONE, label="PHONE", start=33, end=41, confidence=0.9
            ),
            EntityPrediction(text=DATE, label="DATE", start=45, end=55, confidence=0.9),
        ],
        model_name=MODEL,
        timestamp="2026-01-01T00:00:00",
    )


@pytest.fixture
def fake_model():
    with patch("openmed.core.pii.extract_pii", side_effect=_prediction) as mocked:
        yield mocked


def _deidentify(**kwargs):
    kwargs.setdefault("seed", 7)
    kwargs.setdefault("date_shift_days", 10)
    method = kwargs.pop("method", "mask")
    if method != "shift_dates":
        kwargs.pop("date_shift_days")
    return deidentify(TEXT, method=method, **kwargs)


def _receipt_text(result: DeidentificationResult) -> str:
    return json.dumps(result.to_dict()["receipt"], sort_keys=True)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_returns_a_receipt(fake_model, method):
    result = _deidentify(method=method)

    receipt = result.receipt
    assert isinstance(receipt, PolicyReceipt)
    assert receipt.receipt_type == DEIDENTIFICATION_RECEIPT_TYPE
    assert receipt.source_schema == DEIDENTIFICATION_RESULT_SCHEMA
    assert receipt.decision == "completed"
    assert receipt.labels["method"] == method
    assert receipt.labels["language"] == "en"
    assert (
        receipt.labels["model.id"] == "openmed:openmed-pii-superclinical-small-44m-v1"
    )
    assert receipt.flags["detector.ml"] is True
    assert receipt.counts["entities"] == 3
    assert receipt.counts["entities.PERSON"] == 1
    assert receipt.counts["entities.PHONE"] == 1
    assert receipt.counts["entities.DATE"] == 1
    assert (
        sum(
            count for key, count in receipt.counts.items() if key.startswith("actions.")
        )
        == 3
    )
    assert result.to_dict()["receipt"] == receipt.to_dict()
    # The per-span detail stays in the audit report member.
    assert "audit_report" in result.to_dict()


def test_unsigned_receipt_is_explicit_and_carries_no_content_digest(fake_model):
    result = _deidentify()

    payload = result.to_dict()["receipt"]
    assert payload["signature"] is None
    assert payload["digests"] == {}
    assert payload["policy"] is None
    assert verify_policy_receipt(payload, KEY).reason_code == "receipt_unsigned"


def test_signed_receipt_verifies_and_rejects_tampering(fake_model):
    result = _deidentify(
        policy="hipaa_safe_harbor", receipt_key=KEY, receipt_key_id="site-key-1"
    )
    payload = result.to_dict()["receipt"]

    verification = verify_policy_receipt(payload, KEY, key_id="site-key-1")
    assert verification.valid and verification.reason_code == "verified"
    assert payload["digests"]["input_text"] == receipt_content_digest(
        KEY, "input_text", TEXT
    )
    assert payload["digests"]["output_text"] == receipt_content_digest(
        KEY, "output_text", result.deidentified_text
    )

    tampered = copy.deepcopy(payload)
    tampered["counts"]["entities"] = 0
    assert verify_policy_receipt(tampered, KEY).reason_code == "signature_mismatch"
    relabeled = copy.deepcopy(payload)
    relabeled["labels"]["method"] = "remove"
    assert not verify_policy_receipt(relabeled, KEY).valid
    assert verify_policy_receipt(payload, OTHER_KEY).reason_code == (
        "signature_mismatch"
    )
    assert verify_policy_receipt(payload, KEY, key_id="other").reason_code == (
        "signature_key_mismatch"
    )


def test_same_input_policy_and_key_give_identical_digests(fake_model):
    first = _deidentify(policy="hipaa_safe_harbor", receipt_key=KEY)
    second = _deidentify(policy="hipaa_safe_harbor", receipt_key=KEY)
    other_policy = _deidentify(policy="gdpr_art9_health", receipt_key=KEY)
    other_key = _deidentify(policy="hipaa_safe_harbor", receipt_key=OTHER_KEY)

    assert first.receipt.to_dict() == second.receipt.to_dict()
    assert first.receipt.receipt_digest == second.receipt.receipt_digest
    assert first.receipt.policy.policy_id == "hipaa_safe_harbor"
    assert other_policy.receipt.policy.policy_id == "gdpr_art9_health"
    assert first.receipt.policy.digest != other_policy.receipt.policy.digest
    assert (
        first.receipt.digests["input_text"] != other_key.receipt.digests["input_text"]
    )


def test_policy_digest_tracks_the_resolved_profile():
    from openmed.core.policy import load_policy

    profile = load_policy("hipaa_safe_harbor")
    derived = profile.derive(default_action="replace")

    assert receipt_policy("hipaa-safe-harbor") == receipt_policy(profile)
    assert receipt_policy(derived).digest != receipt_policy(profile).digest
    assert receipt_policy(None) is None


@pytest.mark.parametrize("method", ("replace", "format_preserve", "mask"))
def test_receipt_holds_no_text_replacements_or_mapping_values(fake_model, method):
    result = _deidentify(
        method=method,
        keep_mapping=True,
        receipt_key=KEY,
        policy="hipaa_safe_harbor",
    )
    receipt_json = _receipt_text(result)

    assert result.receipt.flags["mapping_returned"] is True
    for sentinel in SENTINELS:
        assert sentinel not in receipt_json
        assert sentinel.lower() not in receipt_json
    for entity in result.pii_entities:
        assert entity.redacted_text
        assert entity.redacted_text not in receipt_json
    for surrogate, original in (result.mapping or {}).items():
        assert surrogate not in receipt_json
        assert original not in receipt_json
    assert result.deidentified_text not in receipt_json


def test_receipt_matches_the_canonical_schema(fake_model):
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(load_schema("policy_receipt"))
    signed = _deidentify(receipt_key=KEY, policy="research_limited_dataset")
    for result in (_deidentify(), signed):
        assert list(validator.iter_errors(result.to_dict()["receipt"])) == []


def test_local_model_paths_are_recorded_as_local(tmp_path):
    local_dir = tmp_path / "synthetic-model"
    local_dir.mkdir()

    assert receipt_model_label(str(local_dir)) == LOCAL_MODEL_LABEL
    assert receipt_model_label("./models/pii") == LOCAL_MODEL_LABEL
    assert receipt_model_label("~/models/pii") == LOCAL_MODEL_LABEL
    assert receipt_model_label("C:\\models\\pii") == LOCAL_MODEL_LABEL
    assert receipt_model_label("org/../escape") == LOCAL_MODEL_LABEL
    assert receipt_model_label(MODEL) == (
        "openmed:openmed-pii-superclinical-small-44m-v1"
    )
    assert receipt_model_label(None) is None

    receipt = build_deidentification_receipt(
        original_text=TEXT,
        deidentified_text="Patient [PERSON]",
        method="mask",
        detectors=[
            type(
                "Detector",
                (),
                {
                    "source": "ml",
                    "model_id": str(local_dir),
                    "model_format": "transformers",
                    "commit": "0123456789abcdef0123456789abcdef01234567",
                    "metadata": {},
                },
            )()
        ],
    )
    assert receipt.labels["model.id"] == LOCAL_MODEL_LABEL
    assert receipt.labels["model.revision"] == (
        "0123456789abcdef0123456789abcdef01234567"
    )
    assert str(tmp_path) not in receipt.to_json()


def test_hand_built_result_gets_an_unsigned_receipt():
    result = DeidentificationResult(
        original_text=TEXT,
        deidentified_text="Patient [PERSON] called [PHONE] on [DATE] for review.",
        pii_entities=[
            PIIEntity(
                text=NAME,
                label="NAME",
                start=8,
                end=25,
                confidence=0.9,
                canonical_label="PERSON",
                action="mask",
            ),
            PIIEntity(text=PHONE, label="custom", start=33, end=41, confidence=0.9),
        ],
        method="mask",
        timestamp=datetime(2026, 1, 1),
    )

    assert result.receipt is not None
    assert result.receipt.signature is None
    assert result.receipt.counts["entities.PERSON"] == 1
    assert result.receipt.counts["entities.unmapped"] == 1
    assert result.to_dict()["receipt"]["labels"]["method"] == "mask"
    assert "receipt" not in repr(result)


def test_results_with_receipts_pickle_and_deep_copy(fake_model):
    result = _deidentify(receipt_key=KEY, policy="hipaa_safe_harbor")

    restored = pickle.loads(pickle.dumps(result))
    copied = copy.deepcopy(result)

    assert restored.receipt == result.receipt
    assert copied.receipt.to_dict() == result.receipt.to_dict()
    assert verify_policy_receipt(restored.receipt, KEY).valid


def test_receipt_does_not_change_result_equality():
    def build(receipt):
        return DeidentificationResult(
            original_text="a",
            deidentified_text="a",
            pii_entities=[],
            method="mask",
            timestamp=datetime(2026, 1, 1),
            receipt=receipt,
        )

    signed = build_deidentification_receipt(
        original_text="a", deidentified_text="a", method="mask", key=KEY
    )
    assert build(None) == build(signed)


def test_reissue_keeps_the_body_and_rekeys_digests(fake_model):
    result = _deidentify(policy="hipaa_safe_harbor", receipt_key=KEY)

    reissued = reissue_deidentification_receipt(
        result.receipt.to_dict(),
        original_text=TEXT,
        deidentified_text=result.deidentified_text,
        key=OTHER_KEY,
        key_id="service-key",
        issued_at="2026-12-01T00:00:00Z",
    )
    unsigned = reissue_deidentification_receipt(
        result.receipt,
        original_text=TEXT,
        deidentified_text=result.deidentified_text,
    )

    assert verify_policy_receipt(reissued, OTHER_KEY, key_id="service-key").valid
    assert not verify_policy_receipt(reissued, KEY).valid
    assert reissued.issued_at == "2026-12-01T00:00:00Z"
    assert reissued.digests["input_text"] == receipt_content_digest(
        OTHER_KEY, "input_text", TEXT
    )
    for member in ("counts", "labels", "flags", "policy", "receipt_type"):
        assert reissued.to_dict()[member] == result.receipt.to_dict()[member]
    assert unsigned.signature is None
    assert unsigned.digests == {}


def test_refresh_recomputes_counts_after_in_place_changes(fake_model):
    result = _deidentify(policy="hipaa_safe_harbor")
    for entity in result.pii_entities:
        entity.action = "hash"
    result.method = "hash"
    result.deidentified_text = "Patient [h1] called [h2] on [h3] for review."

    refreshed = refresh_deidentification_receipt(result, key=KEY, key_id="k1")

    assert refreshed.labels["method"] == "hash"
    assert refreshed.counts["actions.hash"] == 3
    assert "actions.mask" not in refreshed.counts
    assert refreshed.policy == result.receipt.policy
    assert refreshed.labels["model.id"] == result.receipt.labels["model.id"]
    assert refreshed.digests["output_text"] == receipt_content_digest(
        KEY, "output_text", result.deidentified_text
    )
    assert verify_policy_receipt(refreshed, KEY).valid


@pytest.mark.parametrize(
    ("kwargs", "argument"),
    [
        ({"receipt_key": b""}, "receipt_key"),
        ({"receipt_key": ""}, "receipt_key"),
        ({"receipt_key": 42}, "receipt_key"),
        ({"receipt_key": KEY, "receipt_key_id": "bad key id"}, "receipt_key_id"),
    ],
    ids=["empty-bytes", "empty-text", "not-text", "bad-key-id"],
)
def test_malformed_receipt_keys_fail_before_inference(fake_model, kwargs, argument):
    with pytest.raises(ConfigurationError) as raised:
        _deidentify(**kwargs)

    assert raised.value.details == {"argument": argument}
    assert str(KEY) not in str(raised.value)
    fake_model.assert_not_called()


def test_batch_results_carry_receipts():
    from openmed.core.pii import _deidentify_batch

    with patch(
        "openmed.core.pii._extract_pii_batch",
        side_effect=lambda texts, **_: [_prediction() for _ in texts],
    ):
        results = _deidentify_batch(
            [TEXT, TEXT], method="mask", policy="research_limited_dataset"
        )

    assert [result.receipt.policy.policy_id for result in results] == [
        "research_limited_dataset",
        "research_limited_dataset",
    ]
    assert all(result.receipt.counts["entities"] == 3 for result in results)


def test_incremental_digest_matches_the_one_shot_digest():
    hasher = content_digest_hasher(KEY, "output_text")
    for fragment in ("Patient [NAME] ", "called ", "[PHONE]."):
        hasher.update(fragment.encode("utf-8"))

    assert f"hmac-sha256:{hasher.hexdigest()}" == receipt_content_digest(
        KEY, "output_text", "Patient [NAME] called [PHONE]."
    )


def test_extraction_receipt_counts_canonical_labels_without_values():
    entities = _prediction().entities
    receipt = build_pii_extraction_receipt(
        entities=entities,
        model_name=MODEL,
        model_revision="0123456789abcdef0123456789abcdef01234567",
        language="EN",
        original_text=TEXT,
        key=KEY,
        key_id="site-key",
    )

    assert receipt.receipt_type == PII_EXTRACTION_RECEIPT_TYPE
    assert receipt.policy is None
    assert receipt.counts["entities"] == len(entities)
    assert sum(
        value for name, value in receipt.counts.items() if name.startswith("entities.")
    ) == len(entities)
    assert receipt.labels["language"] == "en"
    assert receipt.labels["model.revision"].startswith("0123456")
    # Extraction emits no output text, so only the input is digested.
    assert set(receipt.digests) == {"input_text"}
    assert verify_policy_receipt(receipt, KEY, key_id="site-key").valid
    assert verify_policy_receipt(receipt, OTHER_KEY).reason_code == (
        "signature_mismatch"
    )
    serialized = json.dumps(receipt.to_dict())
    for sentinel in SENTINELS:
        assert sentinel not in serialized


def test_extraction_receipt_without_a_label_counts_unmapped():
    receipt = build_pii_extraction_receipt(entities=[{"start": 0, "end": 4}])

    assert receipt.counts == {"entities": 1, "entities.unmapped": 1}
    assert receipt.labels == {}
    assert receipt.flags == {}
    assert receipt.signature is None
