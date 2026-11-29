"""Every federated payload version needs an offline catalog schema."""

import importlib
import pkgutil
import sys

import pytest

import openmed.training
from openmed.training.private_training_schemas import build_private_training_schemas

_GA = "catalog schema due before GA"


def _exempt(module: str, reasons: dict[str, str]) -> dict[str, str]:
    return {f"openmed.training.{module}.{name}": text for name, text in reasons.items()}


# Keys are fully qualified constant names; values explain intentional exclusions.
# A version that crosses a site/coordinator boundary as a v4.2 wire record and
# has a strict parser is cataloged instead, as an experimental schema.
SCHEMA_EXEMPTIONS: dict[str, str] = {
    **_exempt(
        "federated.adapter_materializer",
        {
            "FEDERATED_GENERATION_SCHEMA_VERSION": (
                "Internal-only: site-local model generation pointer."
            ),
            "FEDERATED_MATERIALIZATION_RECEIPT_SCHEMA_VERSION": (
                "Internal-only: site-local adapter install receipt."
            ),
        },
    ),
    **_exempt(
        "federated.compatibility",
        {
            "FEDERATED_COMPATIBILITY_MATRIX_SCHEMA_VERSION": (
                f"Experimental v4.2 release document compared between builds; {_GA}."
            ),
            "RDP_ACCOUNTANT_SCHEMA_VERSION": (
                "Report-only: the matrix's copy of the RDP accountant report version."
            ),
        },
    ),
    **_exempt(
        "federated.contribution_verifier",
        {
            "FEDERATED_CONTRIBUTION_NOTICE_SCHEMA_VERSION": (
                f"Experimental v4.2 site notice without a strict parser; {_GA}."
            ),
            "FEDERATED_CONTRIBUTION_POLICY_SCHEMA_VERSION": (
                "Internal-only: coordinator contribution scoring policy."
            ),
            "FEDERATED_CONTRIBUTION_REPORT_SCHEMA_VERSION": (
                "Report-only: coordinator scores; a site receives the notice only."
            ),
        },
    ),
    **_exempt(
        "federated.coordinator",
        {
            "FEDERATED_COORDINATOR_JOURNAL_SCHEMA_VERSION": (
                "Internal-only: the coordinator's hash-chained local journal."
            ),
        },
    ),
    **_exempt(
        "federated.dp_mechanism",
        {
            "FEDERATED_DP_DECLARATION_SCHEMA_VERSION": (
                f"Experimental v4.2 declaration still changing in this train; {_GA}."
            ),
            "FEDERATED_DP_EVIDENCE_SCHEMA_VERSION": (
                "Report-only: DP evidence consumed by promotion and release gates."
            ),
            "FEDERATED_DP_MECHANISM_SCHEMA_VERSION": (
                "Internal-only: label in the mechanism digest preimage, not a record."
            ),
            "FEDERATED_DP_SHARE_RECEIPT_SCHEMA_VERSION": (
                f"Experimental v4.2 client receipt without a strict parser; {_GA}."
            ),
        },
    ),
    **_exempt(
        "federated.local_checkpoint",
        {
            "FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION": (
                "Internal-only: encrypted site-local checkpoint header."
            ),
        },
    ),
    **_exempt(
        "federated.local_trainer",
        {
            "FEDERATED_ADAPTER_DELTA_SCHEMA_VERSION": (
                "Internal-only: safetensors metadata tag, not a JSON record."
            ),
            "FEDERATED_LOCAL_UPDATE_SCHEMA_VERSION": (
                "Report-only: site-local training report without a strict parser."
            ),
        },
    ),
    **_exempt(
        "federated.mechanism_compatibility",
        {
            "FEDERATED_AGGREGATION_CONFIGURATION_SCHEMA_VERSION": (
                f"Experimental v4.2 record whose enums change in this train; {_GA}."
            ),
            "FEDERATED_MECHANISM_DECISION_SCHEMA_VERSION": (
                "Report-only: coordinator mechanism compatibility decision."
            ),
            "FEDERATED_MECHANISM_MATRIX_SCHEMA_VERSION": (
                "Internal-only: the built-in mechanism matrix, never exchanged."
            ),
        },
    ),
    **_exempt(
        "federated.metric_disclosure",
        {
            "FEDERATED_METRIC_DECISION_SCHEMA_VERSION": (
                "Report-only: disclosure decision returned to an analyst."
            ),
            "FEDERATED_METRIC_LEDGER_SCHEMA_VERSION": (
                "Internal-only: the coordinator's hash-chained disclosure ledger."
            ),
            "FEDERATED_METRIC_QUERY_SCHEMA_VERSION": (
                f"Experimental v4.2 analyst query, not a site record; {_GA}."
            ),
            "FEDERATED_METRIC_RECEIPT_SCHEMA_VERSION": (
                "Report-only: disclosure receipt returned to an analyst."
            ),
        },
    ),
    **_exempt(
        "federated.rdp_accountant",
        {"RDP_ACCOUNTANT_SCHEMA_VERSION": "Report-only: RDP accounting report."},
    ),
    **_exempt(
        "federated.robust_aggregate",
        {
            "ROBUST_AGGREGATION_SCHEMA_VERSION": (
                "Report-only: coordinator robust-aggregation diagnostics."
            ),
        },
    ),
    **_exempt(
        "federated.round_replay",
        {
            "FEDERATED_REPLAY_COMPARISON_SCHEMA_VERSION": (
                "Internal-only: synthetic replay harness comparison."
            ),
            "FEDERATED_REPLAY_SCENARIO_SCHEMA_VERSION": (
                "Internal-only: synthetic replay harness scenario."
            ),
            "FEDERATED_ROUND_TRANSCRIPT_SCHEMA_VERSION": (
                "Internal-only: synthetic replay harness transcript."
            ),
        },
    ),
    **_exempt(
        "federated.secure_shares",
        {
            "SECURE_AGGREGATE_SCHEMA_VERSION": (
                "Internal-only: revealed sum held by the coordinator, cited by digest."
            ),
        },
    ),
    **_exempt(
        "federated.site_budget",
        {
            "SITE_BUDGET_RECEIPT_SCHEMA_VERSION": (
                "Internal-only: coordinator site-budget ledger receipt."
            ),
            "SITE_BUDGET_SNAPSHOT_SCHEMA_VERSION": (
                "Internal-only: coordinator site-budget ledger snapshot."
            ),
        },
    ),
    **_exempt(
        "federated.update_allowlist",
        {
            "FEDERATED_UPDATE_SCREENING_SCHEMA_VERSION": (
                "Report-only: coordinator update screening result."
            ),
        },
    ),
    **_exempt(
        "federated.update_clipping",
        {
            "UPDATE_CLIPPING_SCHEMA_VERSION": (
                f"Experimental v4.2 label shared by policy and report; {_GA}."
            ),
        },
    ),
    **_exempt(
        "federated_accountant_checkpoint",
        {
            "FEDERATED_ACCOUNTANT_CHECKPOINT_SCHEMA_VERSION": (
                "Internal-only: coordinator accountant checkpoint."
            ),
            "FEDERATED_ACCOUNTANT_RECEIPT_SCHEMA_VERSION": (
                "Internal-only: accountant receipt kept by the coordinator."
            ),
        },
    ),
    **_exempt(
        "federated_artifact_purge",
        {
            "FEDERATED_ARTIFACT_PURGE_SCHEMA_VERSION": (
                "Internal-only: local artifact purge receipt."
            ),
        },
    ),
    **_exempt(
        "federated_client_runner",
        {
            "FEDERATED_CLIENT_CHECKPOINT_SCHEMA_VERSION": (
                "Internal-only: site-local client runner checkpoint."
            ),
            "FEDERATED_CLIENT_RUNNER_SCHEMA_VERSION": (
                "Internal-only: site-local client runner status."
            ),
        },
    ),
    **_exempt(
        "federated_compatibility",
        {
            "FEDERATED_COMPATIBILITY_SCHEMA_VERSION": (
                f"Experimental v4.2 preflight rebuilt in this train; {_GA}."
            ),
        },
    ),
    **_exempt(
        "federated_distributed_noise",
        {
            "FEDERATED_DISTRIBUTED_NOISE_SCHEMA_VERSION": (
                "Report-only: distributed noise calibration record."
            ),
        },
    ),
    **_exempt(
        "federated_egress_report",
        {
            "FEDERATED_EGRESS_APPROVAL_SCHEMA_VERSION": (
                "Internal-only: site-local egress approval."
            ),
            "FEDERATED_EGRESS_REPORT_SCHEMA_VERSION": (
                "Internal-only: site-local egress report reviewed before submission."
            ),
        },
    ),
    **_exempt(
        "federated_holdout_split",
        {
            "FEDERATED_HOLDOUT_LEDGER_SCHEMA_VERSION": (
                "Internal-only: coordinator holdout commitment ledger."
            ),
            "FEDERATED_HOLDOUT_VERIFICATION_SCHEMA_VERSION": (
                "Report-only: holdout commitment verification result."
            ),
        },
    ),
    **_exempt(
        "federated_key_compromise",
        {
            "FEDERATED_KEY_COMPROMISE_SCHEMA_VERSION": (
                "Internal-only: operator-signed incident given to the coordinator."
            ),
            "FEDERATED_KEY_COMPROMISE_STATE_SCHEMA_VERSION": (
                "Internal-only: coordinator hold-registry state."
            ),
        },
    ),
    **_exempt(
        "federated_label_coverage",
        {
            "FEDERATED_LABEL_COVERAGE_EVIDENCE_SCHEMA_VERSION": (
                "Report-only: band-only label coverage evidence."
            ),
        },
    ),
    **_exempt(
        "federated_lora_aggregation",
        {
            "LORA_AGGREGATION_EVIDENCE_SCHEMA_VERSION": (
                "Report-only: LoRA aggregation evidence."
            ),
            "LORA_ROUND_SCHEMA_VERSION": (
                f"Experimental v4.2 round declaration without a strict parser; {_GA}."
            ),
            "LORA_UPDATE_SCHEMA_VERSION": (
                f"Experimental v4.2 update descriptor without a strict parser; {_GA}."
            ),
        },
    ),
    **_exempt(
        "federated_participant_sampling",
        {
            "FEDERATED_PARTICIPANT_SAMPLING_SCHEMA_VERSION": (
                "Report-only: sampling declaration handed to the accountant."
            ),
        },
    ),
    **_exempt(
        "federated_pooled_eval",
        {"POOLED_EVALUATION_SCHEMA_VERSION": "Report-only: pooled evaluation report."},
    ),
    **_exempt(
        "federated_preflight",
        {"FEDERATED_PREFLIGHT_SCHEMA_VERSION": "Report-only: round preflight report."},
    ),
    **_exempt(
        "federated_roster",
        {
            "FEDERATED_ROSTER_EVIDENCE_SCHEMA_VERSION": (
                "Report-only: client roster consistency evidence."
            ),
            "FEDERATED_ROSTER_SCHEMA_VERSION": (
                f"Experimental v4.2 round roster without a strict parser; {_GA}."
            ),
        },
    ),
    **_exempt(
        "federated_server_optimizer",
        {
            "SERVER_OPTIMIZER_STATE_SCHEMA_VERSION": (
                "Internal-only: coordinator server-optimizer state."
            ),
            "SERVER_UPDATE_RECORD_SCHEMA_VERSION": (
                "Internal-only: coordinator server update record."
            ),
        },
    ),
    **_exempt(
        "federated_update_batch",
        {
            "FEDERATED_UPDATE_BATCH_SCHEMA_VERSION": (
                "Report-only: update batch preflight report."
            ),
        },
    ),
    **_exempt(
        "federated_weighting_sensitivity",
        {
            "FEDERATED_WEIGHTING_SENSITIVITY_SCHEMA_VERSION": (
                "Report-only: weighting sensitivity assessment."
            ),
        },
    ),
}


def _federated_versions() -> dict[str, str]:
    modules = []
    for info in pkgutil.iter_modules(
        openmed.training.__path__, prefix="openmed.training."
    ):
        if not info.name.startswith("openmed.training.federated"):
            continue
        module = importlib.import_module(info.name)
        modules.append(module)
        if info.ispkg:
            modules.extend(
                importlib.import_module(child.name)
                for child in pkgutil.walk_packages(
                    module.__path__, prefix=module.__name__ + "."
                )
            )
    return {
        f"{module.__name__}.{name}": value
        for module in modules
        for name, value in vars(module).items()
        if name.endswith("_SCHEMA_VERSION")
        and isinstance(value, str)
        and value.startswith("openmed.training.federated")
    }


def _check_schema_coverage() -> None:
    versions = _federated_versions()
    # Experimental catalog entries count as coverage too: the v4.2 schedule,
    # contribution floor and round-manifest schemas live outside the stable
    # render.
    covered = {
        schema["properties"]["schema_version"]["const"]
        for schema in build_private_training_schemas(include_experimental=True).values()
    }
    missing = {name for name, value in versions.items() if value not in covered}
    stale = set(SCHEMA_EXEMPTIONS) - missing
    assert not stale, f"Stale schema exemptions: {sorted(stale)}"
    assert all(reason.strip() for reason in SCHEMA_EXEMPTIONS.values())
    uncovered = missing - SCHEMA_EXEMPTIONS.keys()
    assert not uncovered, f"Missing catalog schemas: {sorted(uncovered)}"


def test_every_federated_payload_version_has_a_catalog_schema():
    _check_schema_coverage()


def test_new_module_without_schema_is_detected(tmp_path, monkeypatch):
    (tmp_path / "federated_synthetic.py").write_text(
        'SYNTHETIC_SCHEMA_VERSION = "openmed.training.federated_synthetic.v1"\n'
    )
    monkeypatch.setattr(
        openmed.training, "__path__", [*openmed.training.__path__, str(tmp_path)]
    )
    importlib.invalidate_caches()
    try:
        with pytest.raises(
            AssertionError, match="federated_synthetic.SYNTHETIC_SCHEMA_VERSION"
        ):
            _check_schema_coverage()
    finally:
        # Drop the synthetic module so later tests never see it.
        sys.modules.pop("openmed.training.federated_synthetic", None)
        vars(openmed.training).pop("federated_synthetic", None)


def test_stale_exemption_fails(monkeypatch):
    monkeypatch.setitem(
        SCHEMA_EXEMPTIONS,
        "openmed.training.federated_round.FEDERATED_ROUND_SCHEMA_VERSION",
        "Synthetic stale exemption for an already covered version.",
    )
    with pytest.raises(AssertionError, match="Stale schema exemptions"):
        _check_schema_coverage()
