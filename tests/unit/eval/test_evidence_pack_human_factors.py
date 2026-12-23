"""Human-factors lane consistency and verifier robustness."""

from datetime import datetime, timedelta

import pytest

from openmed.core.schemas import schema_fingerprint
from openmed.eval.evidence_pack import EvidencePackError, lanes
from openmed.eval.evidence_pack.verify import sign_evidence_pack, verify_evidence_pack
from tests.unit.eval.test_evidence_pack_lanes import (
    build_human_factors_pack,
    human_factors_inputs,
)


def test_snapshot_rows_must_carry_the_registered_tier(tmp_path):
    data = human_factors_inputs()
    data["use_error_snapshot"]["counts"][0]["tier"] = "informational"
    data["use_error_snapshot_digest"] = schema_fingerprint(data["use_error_snapshot"])
    with pytest.raises(EvidencePackError, match="^invalid_use_error_snapshot$"):
        build_human_factors_pack(tmp_path, data)


def test_verifier_survives_a_capability_without_a_lane_table(tmp_path, monkeypatch):
    pack, _ = build_human_factors_pack(tmp_path, human_factors_inputs())
    signed = sign_evidence_pack(pack, key_id="review", key=b"k" * 32)
    tables = {k: v for k, v in lanes._CAPABILITIES.items() if k != "decisions"}
    monkeypatch.setattr(lanes, "_CAPABILITIES", tables)
    result = verify_evidence_pack(
        signed.to_json(),
        key_id="review",
        key=b"k" * 32,
        as_of=datetime.fromisoformat(pack.to_dict()["generated_at"]),
        max_age=timedelta(days=1),
    )
    assert result.exit_code == 1 and "unknown_capability" in result.reasons
