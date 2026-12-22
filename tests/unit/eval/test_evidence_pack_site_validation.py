"""Verified site validation studies in ordinary evidence builds."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from openmed.clinical.validation import StudyConfig, run_validation_study
from openmed.eval.evidence_pack.build import build_evidence_pack
from openmed.eval.evidence_pack.lanes import site_validation_lane

KEY = b"site-reviewer-test-key-only"
SAMPLE = (
    Path(__file__).resolve().parents[3]
    / "tests/fixtures/clinical/validation_sample.jsonl"
)


def study(accepted=True):
    return run_validation_study(
        StudyConfig(
            dataset_path=SAMPLE,
            model_name="synthetic-model",
            dataset_id="/private/site/data",
            data_revision="site-revision-canary",
        ),
        runner=lambda fixture, *args: fixture.gold_spans if accepted else [],
        signing_key=KEY,
    ).to_dict()


def test_site_study_projected_in_pack(tmp_path):
    report = study()
    raw = json.dumps(report).encode()
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / (digest + ".json")).write_bytes(raw)
    (tmp_path / "reports.json").write_text(
        json.dumps(
            [{"lane": "site_validation", "type": "validation_report", "sha256": digest}]
        )
    )
    pack = build_evidence_pack(
        "deidentify",
        tmp_path,
        generated_at=datetime.now(timezone.utc),
        site_validation_key=KEY,
    )
    lane = next(x for x in pack.to_dict()["lanes"] if x["id"] == "site_validation")
    assert lane["state"] == "success" and lane["report_digest"] == report["repro_hash"]
    assert lane["metrics"]["recall"] == 1
    assert {x["id"] for x in pack.to_dict()["frozen_inputs"]} >= {
        "site_validation_dataset_id",
        "site_validation_data_revision",
    }
    assert (
        "/private/site" not in pack.to_json()
        and "site-revision-canary" not in pack.to_json()
    )
    (tmp_path / (digest + ".json")).write_bytes(b"{}")
    pack = build_evidence_pack(
        "deidentify",
        tmp_path,
        generated_at=datetime.now(timezone.utc),
        site_validation_key=KEY,
    )
    lane = next(x for x in pack.to_dict()["lanes"] if x["id"] == "site_validation")
    assert lane["reason_code"] == "site_validation_unverified" and not lane["metrics"]


def test_unaccepted_and_untrusted_reports():
    report = study(False)
    lane, _ = site_validation_lane(report, KEY)
    assert (
        lane["state"] == "failure"
        and lane["reason_code"] == "site_validation_not_accepted"
    )
    for key in (None, b"other-key"):
        lane, refs = site_validation_lane(report, key)
        assert lane["state"] == "failure" and not refs and not lane["metrics"]
    report["metrics"]["overall"]["precision"] = 0.314
    lane, refs = site_validation_lane(report, KEY)
    assert lane["reason_code"] == "site_validation_unverified" and not refs


def test_unverifiable_attached_study_blocks_but_unaccepted_study_does_not(tmp_path):
    from datetime import timedelta

    from openmed.eval.evidence_pack.verify import (
        sign_evidence_pack,
        verify_evidence_pack,
    )
    from tests.unit.eval.test_evidence_pack_fixture import CLOCK, rebuild

    rebuild(tmp_path)
    base = json.loads((tmp_path / "reports.json").read_text())

    def pack_with(report, key=KEY):
        raw = json.dumps(report).encode()
        digest = hashlib.sha256(raw).hexdigest()
        (tmp_path / (digest + ".json")).write_bytes(raw)
        row = {"lane": "site_validation", "type": "validation_report", "sha256": digest}
        (tmp_path / "reports.json").write_text(json.dumps([*base, row]))
        return build_evidence_pack(
            "deidentify", tmp_path, generated_at=CLOCK, site_validation_key=key
        )

    tampered = study()
    tampered["metrics"]["overall"]["precision"] = 0.314
    blocked = pack_with(tampered)
    assert blocked.lane_blockers() == (
        "unverified:site_validation:site_validation_unverified",
    )
    signed = sign_evidence_pack(blocked, key_id="review", key=b"k" * 32)
    result = verify_evidence_pack(
        signed.to_json(),
        key_id="review",
        key=b"k" * 32,
        as_of=CLOCK,
        max_age=timedelta(days=1),
    )
    assert result.exit_code == 1 and "incomplete_lane" in result.reasons
    assert pack_with(study(), key=None).lane_blockers() == (
        "unverified:site_validation:site_validation_key_required",
    )
    assert pack_with(study(False)).lane_blockers() == ()
