"""Multi-node synthetic federation acceptance and chaos suite (#3211).

Six synthetic sites and a durable coordinator run one round through the real
private-learning modules: enrollment, local clipped training, fixed-point
encoding, distributed DP noise shares, pairwise masking, dropout recovery,
privacy accounting, aggregate commitments, sealed evaluation with drift,
signed round evidence and an explicit promotion review. The chaos cases inject
retries, reordering, dropouts, a coordinator crash, malicious updates,
consent withdrawal, identity revocation, budget exhaustion, schema mismatches,
unsafe mechanism combinations and tampering, and every one must fail closed
with value-free codes. ``tests/fixtures/training/synthetic_federation.py``
lists which port uses which implementation and the few stand-ins.
"""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from openmed.training.federated.mechanism_compatibility import (
    FederatedMechanismCompatibilityError,
)
from openmed.training.federated_round import FederatedRoundState
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES
from tests.fixtures.training.federated_coordinator import SimulatedCrash
from tests.fixtures.training.synthetic_federation import (
    ACCEPTANCE_PLAN,
    SITE_COUNT,
    SITE_LABELS,
    ChaosPlan,
    FederationRun,
    drive_federation,
    resume_federation,
    run_federation,
    screen_plaintext_updates,
    start_federation,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings(
        "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
    ),
    pytest.mark.skipif(
        find_spec("cryptography") is None,
        reason='requires the cryptography package from "openmed[federated]"',
    ),
]

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "run_federated_acceptance.py"
State = FederatedRoundState

# Commitments of the acceptance plan. Every supported environment must
# reproduce them; a change here is a change to a private-learning contract.
GOLDEN_ACCEPTANCE = {
    "manifest_digest": (
        "sha256:88be5077206bca98ebb619d8babb821f03fd196c04ba1abb2939c4fea600292b"
    ),
    "aggregate_digest": (
        "sha256:17405979b30456d8570be26ee18873247df616f6823fa2d4735e353a1b636d14"
    ),
    "commitment_digest": (
        "sha256:8b3b981c907e6b61d9cf81778e95b1154130ed8e3988d5982caaf69f6d3719a0"
    ),
    "privacy_report_digest": (
        "sha256:1e5c741ad0da19249905313ceb424937ebb879231a3177ce2c825fa8a4b7b30b"
    ),
    "evidence_digest": (
        "sha256:6302d5eec68774408005117587c97bc6f5c7f4bab0d5f598cfbae72f73a30afc"
    ),
    "decision_id": (
        "sha256:2c9c3b1b18d01077bc57c093b3bbf43db7c19e496e3d3cb970da24ea72073201"
    ),
}
CHANGES_WITH_THE_RUN = ("journal_head",)


def _run(tmp_path: Path, name: str, plan: ChaosPlan | None = None, **kwargs):
    directory = tmp_path / name
    directory.mkdir()
    return run_federation(directory, plan, **kwargs)


def _commitments(summary: dict[str, object]) -> dict[str, object]:
    return {
        key: value for key, value in summary.items() if key not in CHANGES_WITH_THE_RUN
    }


def _assert_value_free(run: FederationRun) -> None:
    rendered = run.federation.outputs(run.coordinator)
    rendered += json.dumps(run.summary())
    for case in FORBIDDEN_FIELD_CASES:
        assert f'"{case.field}"' not in rendered
        if case.marker is not None:
            assert case.marker not in rendered
    for label in SITE_LABELS:
        assert label not in rendered
    assert "synthetic note" not in rendered
    assert "synthetic/base-model" not in rendered


def _journal_kinds(run: FederationRun) -> list[tuple[str, str | None, int]]:
    path = run.federation.directory / "round" / "journal.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    return [
        (entry["kind"], entry["data"].get("operation"), entry["epoch"])
        for entry in entries
    ]


# Acceptance -------------------------------------------------------------------


def test_seeded_round_runs_every_real_component_to_promotion(tmp_path) -> None:
    run = _run(tmp_path, "baseline")
    summary = run.summary()
    federation = run.federation
    assert summary["state"] == "promoted"
    assert (summary["enrolled_count"], summary["accepted_count"]) == (6, 6)
    assert summary["mechanism_combination"] == "masked-sum"
    assert summary["privacy_charges"] == 1
    assert summary["site_budget_receipts"] == 2
    assert summary["decision_outcome"] == "promote"
    assert all(
        summary[key]
        for key in (
            "aggregate_digest",
            "commitment_digest",
            "codec_digest",
            "dp_evidence_digest",
            "evidence_digest",
            "drift_report_digest",
            "decision_id",
        )
    )
    assert federation.verify_stored_evidence() == "verified"
    assert federation.evidence.decision == "accepted"
    # The exact discrete sampler (#4213) runs over the DP mechanism's seeded
    # test randomness, so its evidence is marked ineligible.
    assert federation.dp_evidence.eligible is False
    assert "test_randomness" in federation.dp_evidence.ineligibility_reasons
    assert len(federation.aggregate_mean()) == 8
    assert [kind for kind, _, _ in _journal_kinds(run)].count(
        "contribution_accepted"
    ) == SITE_COUNT
    _assert_value_free(run)


def test_acceptance_commitments_are_pinned_and_reproducible(tmp_path) -> None:
    first = _run(tmp_path, "first", ACCEPTANCE_PLAN).summary()
    second = _run(tmp_path, "second", ACCEPTANCE_PLAN).summary()
    assert first == second
    for key, value in GOLDEN_ACCEPTANCE.items():
        assert first[key] == value, key
    assert (first["accepted_count"], first["recovered_count"]) == (5, 1)
    assert first["state"] == "promoted"


def test_fresh_process_prints_the_same_value_free_summary(tmp_path) -> None:
    expected = _run(tmp_path, "in-process", ACCEPTANCE_PLAN).summary()
    child = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        env={
            **{k: v for k, v in os.environ.items() if k != "HF_TOKEN"},
            "PYTHONHASHSEED": "11",
        },
    )
    assert json.loads(child.stdout) == expected
    assert child.stdout.count("\n") == 1
    assert child.stderr == ""


def test_round_opens_no_network_connection(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    assert _run(tmp_path, "offline").summary()["state"] == "promoted"


# Network chaos and dropouts -------------------------------------------------------


def test_retries_replays_and_reordering_change_no_commitment(tmp_path) -> None:
    baseline = _run(tmp_path, "baseline").summary()
    plan = ChaosPlan(reorder=True, replay=True, resubmit=True)
    run = _run(tmp_path, "chaos", plan)
    summary = run.summary()
    assert summary["rejections"] == {"replayed_message": SITE_COUNT}
    for key in ("aggregate_digest", "commitment_digest", "evidence_digest"):
        assert summary[key] == baseline[key]
    accepted = [kind for kind, _, _ in _journal_kinds(run)]
    assert accepted.count("contribution_accepted") == SITE_COUNT
    _assert_value_free(run)


def test_dropout_after_sharing_is_recovered(tmp_path) -> None:
    run = _run(tmp_path, "dropout", ChaosPlan(dropouts=frozenset({2})))
    summary = run.summary()
    assert summary["state"] == "promoted"
    assert (summary["accepted_count"], summary["recovered_count"]) == (5, 1)
    operations = [
        op for kind, op, _ in _journal_kinds(run) if kind == "operation_started"
    ]
    assert "dropout_recovery" in operations


def test_dropouts_below_the_quorum_abort_before_any_charge(tmp_path) -> None:
    summary = _run(
        tmp_path, "dropouts", ChaosPlan(dropouts=frozenset({2, 3}))
    ).summary()
    assert (summary["state"], summary["reason_code"]) == ("aborted", "quorum_not_met")
    assert summary["privacy_charges"] == 0
    assert summary["aggregate_digest"] is None


# Coordinator restart --------------------------------------------------------------


def test_crash_after_the_charge_resumes_without_double_counting(tmp_path) -> None:
    baseline = _run(tmp_path, "baseline").summary()
    directory = tmp_path / "crash"
    directory.mkdir()
    run = start_federation(directory, ChaosPlan(crash_after_charge=True))
    with pytest.raises(SimulatedCrash):
        drive_federation(run)
    assert run.coordinator.status().pending_operations == ("accounting",)
    assert run.federation.privacy_charges == 1
    resume_federation(run)
    summary = run.summary()
    assert summary["state"] == "promoted"
    assert summary["privacy_charges"] == 1
    assert summary["site_budget_receipts"] == 2
    assert _commitments(summary) == _commitments(baseline)
    kinds = _journal_kinds(run)
    assert ("operation_started", "accounting", 1) in kinds
    assert ("operation_committed", "accounting", 2) in kinds
    assert [kind for kind, _, _ in kinds].count("contribution_accepted") == SITE_COUNT
    _assert_value_free(run)


# Malicious and invalid updates -----------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("foreign_model", "invalid_metadata"),
        ("schema_mismatch", "unknown_version"),
        ("truncated_update", "invalid_json"),
        ("tampered_envelope", "payload_digest_mismatch"),
    ],
)
def test_malicious_updates_are_rejected_and_recovered(tmp_path, kind, code) -> None:
    run = _run(tmp_path, kind, ChaosPlan(malicious={0: kind}))
    summary = run.summary()
    assert summary["rejections"] == {code: 1}
    assert summary["state"] == "promoted"
    assert (summary["accepted_count"], summary["recovered_count"]) == (5, 1)
    _assert_value_free(run)


def test_rejected_updates_never_reach_the_aggregate(tmp_path) -> None:
    digests = {
        kind: _run(tmp_path, kind, ChaosPlan(malicious={0: kind})).summary()[
            "aggregate_digest"
        ]
        for kind in ("foreign_model", "tampered_envelope")
    }
    assert len(set(digests.values())) == 1


def test_plaintext_lane_quarantines_malicious_updates() -> None:
    # Under masking no shipped module sees an individual update, so the
    # allowlist (#2824) and the contribution verifier (#2831) run here, on
    # plaintext clipped updates.
    outcome = screen_plaintext_updates()
    for index in range(SITE_COUNT):
        assert outcome[f"site-{index}"]["verifier"] == "accept"
    assert outcome["scaled"]["reasons"] == ["norm_exceeds_clipping_bound"]
    assert outcome["sign_flipped"]["reasons"] == ["opposes_aggregate"]
    assert outcome["non_finite"]["allowlist"] == "quarantined"
    assert outcome["extra_parameter"] == {
        "allowlist": "quarantined",
        "reasons": ["unexpected_parameter"],
    }
    for label in ("scaled", "sign_flipped", "non_finite"):
        assert outcome[label]["verifier"] == "quarantine"
    assert outcome == screen_plaintext_updates()


def test_per_client_scoring_under_masking_is_refused(tmp_path) -> None:
    with pytest.raises(FederatedMechanismCompatibilityError) as caught:
        _run(tmp_path, "scoring", ChaosPlan(contribution_scoring="per_client"))
    assert caught.value.code == "incompatible_mechanisms"
    assert "individual_updates_unavailable" in caught.value.reason_codes


# Governance and identity --------------------------------------------------------------


@pytest.mark.parametrize(
    ("plan", "code"),
    [
        (ChaosPlan(withdrawn=frozenset({1})), "data_use_denied"),
        (ChaosPlan(revoked=frozenset({4})), "revoked_participant"),
        (ChaosPlan(schema_mismatch=frozenset({5})), "unsupported_protocol_version"),
    ],
    ids=["consent_withdrawn", "identity_revoked", "protocol_mismatch"],
)
def test_ineligible_sites_are_excluded_before_enrollment(tmp_path, plan, code) -> None:
    run = _run(tmp_path, "excluded", plan)
    summary = run.summary()
    assert summary["exclusions"] == {code: 1}
    assert (summary["enrolled_count"], summary["accepted_count"]) == (5, 5)
    assert summary["recovered_count"] == 0
    assert summary["state"] == "promoted"
    _assert_value_free(run)


# Budgets -----------------------------------------------------------------------------


def test_exhausted_federation_budget_aborts_before_aggregation(tmp_path) -> None:
    run = _run(tmp_path, "exhausted", ChaosPlan(prior_rounds=2))
    summary = run.summary()
    assert (summary["state"], summary["reason_code"], summary["detail"]) == (
        "aborted",
        "privacy_gate_failed",
        "privacy_budget_exhausted",
    )
    assert summary["privacy_charges"] == 0
    assert summary["aggregate_digest"] is None
    assert summary["dp_evidence_digest"] is None
    _assert_value_free(run)


def test_site_without_budget_blocks_the_whole_round(tmp_path) -> None:
    run = _run(tmp_path, "tight", ChaosPlan(tight_site=3))
    summary = run.summary()
    assert (summary["state"], summary["detail"]) == ("aborted", "site_budget_exhausted")
    assert summary["privacy_charges"] == 0
    assert all(
        run.federation.budgets.consumed_epsilon(ref) == 0.0
        for ref in run.federation.budgets.site_refs
    )


def test_one_prior_round_still_fits_the_budget(tmp_path) -> None:
    baseline = _run(tmp_path, "baseline").summary()
    summary = _run(tmp_path, "prior", ChaosPlan(prior_rounds=1)).summary()
    assert summary["state"] == "promoted"
    assert summary["aggregate_digest"] == baseline["aggregate_digest"]
    assert summary["privacy_report_digest"] != baseline["privacy_report_digest"]


# Integrity ----------------------------------------------------------------------------


def test_tampered_aggregate_fails_its_commitment_and_keeps_the_charge(
    tmp_path,
) -> None:
    run = _run(tmp_path, "aggregate", ChaosPlan(tamper_aggregate=True))
    summary = run.summary()
    assert (summary["state"], summary["reason_code"], summary["detail"]) == (
        "aborted",
        "round_error",
        "commitment_failed",
    )
    assert summary["privacy_charges"] == 1
    assert summary["decision_id"] is None


def test_tampered_evidence_blocks_promotion(tmp_path) -> None:
    run = _run(tmp_path, "evidence", ChaosPlan(tamper_evidence=True))
    summary = run.summary()
    assert run.federation.verify_stored_evidence() == "signature_mismatch"
    assert summary["decision_outcome"] == "hold"
    assert "assurance.round_evidence_unverified" in run.decision.reason_codes
    assert summary["state"] == "evaluating"
    status = run.coordinator.status()
    assert not status.suspended
    _assert_value_free(run)


def test_seeded_dp_evidence_is_held_at_the_promotion_gate(tmp_path) -> None:
    # Without the reviewer accepting the seeded sampler stand-in, the DP
    # evidence from test randomness is ineligible and the gate holds.
    run = _run(tmp_path, "seeded", accept_seeded_dp=False)
    summary = run.summary()
    assert run.federation.dp_evidence.eligible is False
    assert summary["decision_outcome"] == "hold"
    assert run.decision.reason_codes == ("privacy.privacy_account_ineligible",)
    assert summary["state"] == "evaluating"
    assert run.coordinator.lifecycle.state is not State.PROMOTED
    _assert_value_free(run)


def test_unapproved_promotion_is_never_applied(tmp_path) -> None:
    run = _run(tmp_path, "unapproved", approve=False)
    assert run.decision.outcome.value == "hold"
    assert "approval_required" in run.decision.reason_codes
    assert run.summary()["state"] == "evaluating"


@pytest.mark.parametrize(
    ("evaluation", "state", "reason"),
    [
        ("hold", "held", "quality_review_required"),
        ("rollback", "aborted", "quality_gate_failed"),
    ],
)
def test_degraded_evaluation_never_promotes(
    tmp_path, evaluation, state, reason
) -> None:
    run = _run(tmp_path, evaluation, ChaosPlan(evaluation=evaluation))
    summary = run.summary()
    assert (summary["state"], summary["reason_code"]) == (state, reason)
    assert summary["decision_id"] is None
    assert run.coordinator.lifecycle.state is not State.PROMOTED


def test_every_plan_field_is_exercised() -> None:
    covered = {
        "seed",
        "dropouts",
        "withdrawn",
        "revoked",
        "schema_mismatch",
        "malicious",
        "reorder",
        "replay",
        "resubmit",
        "prior_rounds",
        "tight_site",
        "tamper_aggregate",
        "tamper_evidence",
        "crash_after_charge",
        "evaluation",
        "contribution_scoring",
    }
    assert {item.name for item in dataclasses.fields(ChaosPlan)} == covered
