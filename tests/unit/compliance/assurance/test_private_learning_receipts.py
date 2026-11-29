"""Conformance tests for private-learning PolicyReceipt projections (#5309)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.compliance.assurance import private_learning_receipts as plr
from openmed.compliance.governance.contribution_ledger import (
    ContributionLedger,
    ContributionReceipt,
    ContributionRole,
    verify_ledger,
)
from openmed.core.schemas import load_schema
from openmed.core.schemas.policy_receipt import (
    POLICY_RECEIPT_PROJECTIONS,
    PolicyReceipt,
    PolicyReceiptError,
    PolicyReceiptProjectionRegistry,
    project_policy_receipt,
)
from openmed.training.federated.adapter_materializer import (
    FederatedMaterializationOutcome,
    FederatedMaterializationReceipt,
)
from openmed.training.federated.aggregate_commitment import (
    AggregateCommitmentTree,
    AggregateExclusionReceipt,
    AggregateInclusionReceipt,
    verify_exclusion_receipt,
    verify_inclusion_receipt,
)
from openmed.training.federated.dp_mechanism import FederatedDpShareReceipt
from openmed.training.federated.metric_disclosure import (
    DisclosureControl,
    DisclosureLimitation,
    DisclosurePrivacyUnit,
    MetricDisclosureReceipt,
)
from openmed.training.federated.secure_shares import (
    MaskingRoster,
    SecureAggregate,
    SecureAggregationParameters,
)
from openmed.training.federated.site_budget import (
    SiteBudgetEvent,
    SiteBudgetReason,
    SiteBudgetReceipt,
    SiteBudgetReceiptEntry,
    SiteBudgetRefusalCode,
)
from openmed.training.federated_metrics import (
    FederatedMetricEnvelope,
    FederatedMetricKind,
    FederatedPrivacyMechanism,
    FederatedUncertaintyMethod,
    build_federated_metric_envelope,
)
from openmed.training.federated_round import FederatedRoundState
from openmed.training.federated_status import (
    FederatedRoundReasonCode,
    FederatedRoundStatus,
    build_federated_round_status,
)
from openmed.utils.stability import read_module_stability
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

ROOT = Path(__file__).resolve().parents[4]
AGGREGATES = ("sha256:" + "b" * 64, "sha256:" + "a" * 64)


def _sha(label: str) -> str:
    return (
        "sha256:" + hashlib.sha256(f"synthetic-receipts/{label}".encode()).hexdigest()
    )


# Synthetic identifiers and float parameters that no envelope may carry.
SITE_REFS = (_sha("site/a"), _sha("site/b"), _sha("site/c"))
SLICE_ID = "synthetic_slice_sentinel"
ACCOUNTANT_CONTEXT = "Synthetic-Accountant-Sentinel"
EPSILONS = (0.371, 0.229, 1.75)
DELTA = 3.5e-07
PARTICIPANTS = tuple(f"rp-{index:032x}" for index in range(1, 6))
LEDGER_ID = "fed-synthetic-receipts"
LEDGER_KEY = b"synthetic-receipt-ledger-key-0001-abcdefgh"
HOLDER_LABEL = "Sentinel Synthetic Regional Hospital"
POLICY_VERSION = 48213


def _status(digests: tuple[str, ...] = AGGREGATES, **overrides) -> FederatedRoundStatus:
    arguments = {
        "state": FederatedRoundState.PROMOTED,
        "participant_count": 8,
        "completed_participant_count": 7,
        "required_quorum": 6,
        "aggregate_digest_refs": digests,
    }
    arguments.update(overrides)
    return build_federated_round_status(**arguments)


def _metric(participants: int = 12) -> FederatedMetricEnvelope:
    return build_federated_metric_envelope(
        metric_id="bounded_utility_mean",
        metric_kind=FederatedMetricKind.BOUNDED_MEAN,
        aggregate_value=7.25,
        clipping_lower_bound=0.0,
        clipping_upper_bound=10.0,
        privacy_mechanism=FederatedPrivacyMechanism.THRESHOLD_ONLY,
        privacy_mechanism_version="v1",
        participant_count=participants,
        uncertainty_method=FederatedUncertaintyMethod.CONFIDENCE_INTERVAL,
        uncertainty_lower_bound=6.8,
        uncertainty_upper_bound=7.7,
        confidence_level=0.9,
    )


def _site_budget(
    event: SiteBudgetEvent = SiteBudgetEvent.RESERVED,
    reasons: tuple[SiteBudgetReason, ...] = (
        SiteBudgetReason.RESERVED,
        SiteBudgetReason.RESERVED,
        SiteBudgetReason.RESERVED,
    ),
    refusal: SiteBudgetRefusalCode | None = None,
    previous: str | None = None,
) -> SiteBudgetReceipt:
    return SiteBudgetReceipt(
        sequence=1 if previous is None else 2,
        event=event,
        round_ref=_sha("round/7"),
        round_index=7,
        entries=tuple(
            SiteBudgetReceiptEntry(site_ref=site, epsilon=epsilon, reason=reason)
            for site, epsilon, reason in zip(SITE_REFS, EPSILONS, reasons)
        ),
        refusal_code=refusal,
        previous_digest=previous,
    )


def _refused_site_budget() -> SiteBudgetReceipt:
    return _site_budget(
        SiteBudgetEvent.REFUSED,
        (
            SiteBudgetReason.NOT_CHARGED,
            SiteBudgetReason.EPSILON_EXCEEDS_CEILING,
            SiteBudgetReason.NOT_CHARGED,
        ),
        SiteBudgetRefusalCode.SITE_REFUSED,
        previous=_site_budget().digest,
    )


def _disclosure(private: bool = True, suppressed: bool = False):
    limitations = (
        (
            DisclosureLimitation.FLOATING_POINT_NOISE,
            DisclosureLimitation.GROUP_SIZE_METADATA_USES_EXACT_COUNTS,
            DisclosureLimitation.SLICE_OVERLAP_NOT_AUDITED,
        )
        if private
        else (
            DisclosureLimitation.NO_FORMAL_PRIVACY_GUARANTEE,
            DisclosureLimitation.SLICE_OVERLAP_NOT_AUDITED,
        )
    )
    return MetricDisclosureReceipt(
        query_digest=_sha("query"),
        population_digest=_sha("population"),
        ledger_sequence=3,
        ledger_entry_digest=_sha("ledger/3"),
        metric_id="bounded_utility_mean",
        slice_id=SLICE_ID,
        site_count=3,
        privacy_unit=DisclosurePrivacyUnit.PATIENT,
        disclosure_control=(
            DisclosureControl.PRIVATE_AGGREGATE_RELEASE
            if private
            else DisclosureControl.METADATA_SUPPRESSION
        ),
        privacy_mechanism=(
            FederatedPrivacyMechanism.LAPLACE
            if private
            else FederatedPrivacyMechanism.THRESHOLD_ONLY
        ),
        privacy_mechanism_version="v1",
        suppressed=suppressed,
        formal_privacy_claim="differential_privacy" if private else None,
        epsilon=EPSILONS[2] if private else None,
        delta=DELTA if private else None,
        accountant_context=ACCOUNTANT_CONTEXT if private else None,
        test_only=False,
        limitations=limitations,
        drift_report_digest=_sha("drift") if private else None,
    )


def _materialization(rollback: bool = False) -> FederatedMaterializationReceipt:
    generation = hashlib.sha256(b"synthetic-generation/2").hexdigest()
    previous = hashlib.sha256(b"synthetic-generation/1").hexdigest()
    return FederatedMaterializationReceipt(
        outcome=(
            FederatedMaterializationOutcome.ROLLED_BACK
            if rollback
            else FederatedMaterializationOutcome.ACTIVATED
        ),
        generation_id=previous if rollback else generation,
        previous_generation_id=generation if rollback else previous,
        candidate_digest=_sha("adapter"),
        decision_id=_sha("decision"),
        base_model_digest=_sha("base-model"),
        round_manifest_digest=_sha("manifest"),
        checks_passed=0 if rollback else 2,
    )


def _first_materialization() -> FederatedMaterializationReceipt:
    return FederatedMaterializationReceipt(
        outcome=FederatedMaterializationOutcome.ACTIVATED,
        generation_id=hashlib.sha256(b"synthetic-generation/1").hexdigest(),
        previous_generation_id=None,
        candidate_digest=_sha("adapter/1"),
        decision_id=_sha("decision/1"),
        base_model_digest=_sha("base-model"),
        round_manifest_digest=_sha("manifest/1"),
        checks_passed=1,
    )


_PARAMETERS = SecureAggregationParameters(
    round_id=_sha("aggregate-round"),
    modulus_bits=32,
    vector_length=2,
    threshold=3,
    max_participants=len(PARTICIPANTS),
)
_ROSTER = MaskingRoster(
    parameters_digest=_PARAMETERS.digest,
    participants=PARTICIPANTS,
    masking_keys=tuple(_sha(f"mask/{name}")[7:] for name in PARTICIPANTS),
)
_UPDATES = {name: _sha(f"update/{name}") for name in PARTICIPANTS}
_EXCLUDED = PARTICIPANTS[-1]


def _tree() -> AggregateCommitmentTree:
    survivors = tuple(sorted(name for name in PARTICIPANTS if name != _EXCLUDED))
    return AggregateCommitmentTree.build(
        parameters=_PARAMETERS,
        roster=_ROSTER,
        accepted={name: _UPDATES[name] for name in survivors},
        aggregate=SecureAggregate(
            parameters_digest=_PARAMETERS.digest,
            roster_digest=_ROSTER.digest,
            survivors=survivors,
            recovered=(_EXCLUDED,),
            modulus_bits=32,
            values=(1, 2),
        ),
    )


def _inclusion() -> AggregateInclusionReceipt:
    return _tree().inclusion_receipt(PARTICIPANTS[0])


def _exclusion() -> AggregateExclusionReceipt:
    return _tree().exclusion_receipt(_EXCLUDED)


def _dp_share(test_randomness: bool = False) -> FederatedDpShareReceipt:
    return FederatedDpShareReceipt(
        mechanism_digest=_sha("dp-mechanism"),
        participant_id=PARTICIPANTS[1],
        test_randomness=test_randomness,
    )


def _ledger() -> tuple[ContributionLedger, tuple[ContributionReceipt, ...]]:
    ledger = ContributionLedger(LEDGER_ID, LEDGER_KEY)
    handle = ledger.participant_handle(HOLDER_LABEL)
    receipts = (
        ledger.append(
            participant_handle=handle,
            round_ref=_sha("round/7"),
            round_role=ContributionRole.PARTICIPANT,
            policy_version=POLICY_VERSION,
            update_commitment=_sha("update/holder"),
        ),
        ledger.append(
            participant_handle=handle,
            round_ref=_sha("round/7"),
            round_role=ContributionRole.REVIEWER,
            policy_version=POLICY_VERSION,
        ),
    )
    return ledger, receipts


#: One synthetic instance builder per registered receipt class. A class
#: registered without an entry here fails ``test_every_registered_projection``.
SYNTHETIC_RECEIPTS: dict[type, tuple[Callable[[], object], ...]] = {
    FederatedRoundStatus: (
        _status,
        lambda: _status(participant_count=3, completed_participant_count=1),
        lambda: _status(
            state=FederatedRoundState.ABORTED,
            reason_code=FederatedRoundReasonCode.QUORUM_NOT_MET,
            participant_count=4,
            completed_participant_count=0,
            aggregate_digest_refs=(),
        ),
    ),
    FederatedMetricEnvelope: (_metric, lambda: _metric(participants=3)),
    SiteBudgetReceipt: (
        _site_budget,
        _refused_site_budget,
        lambda: _site_budget(
            SiteBudgetEvent.COMMITTED,
            (SiteBudgetReason.CONSUMED,) * 3,
            previous=_site_budget().digest,
        ),
    ),
    MetricDisclosureReceipt: (
        _disclosure,
        lambda: _disclosure(private=False),
        lambda: _disclosure(private=False, suppressed=True),
    ),
    FederatedMaterializationReceipt: (
        _first_materialization,
        _materialization,
        lambda: _materialization(rollback=True),
    ),
    AggregateInclusionReceipt: (_inclusion,),
    AggregateExclusionReceipt: (_exclusion,),
    FederatedDpShareReceipt: (_dp_share, lambda: _dp_share(test_randomness=True)),
    ContributionReceipt: (lambda: _ledger()[1][0], lambda: _ledger()[1][1]),
}


def _validator() -> Draft202012Validator:
    return Draft202012Validator(load_schema("policy_receipt"))


def _all_projected() -> list[PolicyReceipt]:
    return [
        plr.project_private_learning_receipt(build())
        for builders in SYNTHETIC_RECEIPTS.values()
        for build in builders
    ]


# --- conformance -----------------------------------------------------------


def test_discovered_receipt_classes_all_have_projections() -> None:
    missing = plr.missing_receipt_projections()

    assert missing == (), (
        f"receipt classes without a PolicyReceipt projection: {missing}"
    )


def test_master_receipt_classes_are_registered() -> None:
    assert set(plr.private_learning_receipt_classes()) >= {
        FederatedMetricEnvelope,
        FederatedRoundStatus,
    }
    for receipt_class in plr.private_learning_receipt_classes():
        assert POLICY_RECEIPT_PROJECTIONS.projection_for(receipt_class) is not None


def test_v4_2_receipt_classes_are_discovered_and_registered() -> None:
    v4_2 = {
        AggregateExclusionReceipt,
        AggregateInclusionReceipt,
        ContributionReceipt,
        FederatedDpShareReceipt,
        FederatedMaterializationReceipt,
        MetricDisclosureReceipt,
        SiteBudgetReceipt,
    }

    assert v4_2 <= set(plr.discover_receipt_classes())
    assert v4_2 <= set(plr.private_learning_receipt_classes())


def test_conformance_names_a_real_class_whose_projection_is_missing() -> None:
    # Negative control on the real packages: drop one projection and the
    # conformance check must name exactly that class.
    registry = PolicyReceiptProjectionRegistry()
    for receipt_class in plr.private_learning_receipt_classes():
        if receipt_class is not SiteBudgetReceipt:
            registry.register(
                receipt_class,
                plr.PRIVATE_LEARNING_RECEIPT_PROJECTIONS.projection_for(receipt_class),
            )

    assert plr.missing_receipt_projections(registry=registry) == (
        "openmed.training.federated.site_budget.SiteBudgetReceipt",
    )


def test_every_registered_projection_validates_against_the_schema() -> None:
    registered = set(plr.private_learning_receipt_classes())

    assert registered == set(SYNTHETIC_RECEIPTS), (
        "add synthetic instances for every registered receipt class"
    )
    validator = _validator()
    for receipt_class, builders in SYNTHETIC_RECEIPTS.items():
        for build in builders:
            record = build()
            assert type(record) is receipt_class
            envelope = plr.project_private_learning_receipt(record)
            assert isinstance(envelope, PolicyReceipt)
            assert list(validator.iter_errors(envelope.to_dict())) == []
            assert PolicyReceipt.from_json(envelope.to_json()) == envelope
            assert envelope.signature is None
            assert project_policy_receipt(record) == envelope


def test_missing_projection_names_the_class(tmp_path, monkeypatch) -> None:
    package = tmp_path / "synthetic_private_learning_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "ledger.py").write_text(
        textwrap.dedent(
            '''
            from typing import Protocol

            from openmed.core.schemas.policy_receipt import PolicyReceipt


            class SuppliedEvidenceReceipt(Protocol):
                """An interface for a receipt another module supplies."""

                @property
                def decision(self) -> str: ...


            class OrphanReceipt:
                """A receipt class nobody registered."""


            class SelfProjectingReceipt:
                def to_policy_receipt(self):
                    return PolicyReceipt(receipt_type="synthetic", decision="ok")


            class _PrivateReceipt:
                pass


            class LedgerEntry:
                pass
            '''
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    classes = plr.discover_receipt_classes(("synthetic_private_learning_pkg",))
    names = [item.__qualname__ for item in classes]

    assert names == ["OrphanReceipt", "SelfProjectingReceipt"]
    assert plr.missing_receipt_projections(classes) == (
        "synthetic_private_learning_pkg.ledger.OrphanReceipt",
    )
    registry = PolicyReceiptProjectionRegistry()
    registry.register(
        classes[0], lambda _: PolicyReceipt(receipt_type="synthetic", decision="ok")
    )
    assert plr.missing_receipt_projections(classes, registry=registry) == ()
    for name in [key for key in sys.modules if key.startswith("synthetic_private")]:
        monkeypatch.delitem(sys.modules, name)


def test_absent_packages_are_skipped() -> None:
    assert plr.discover_receipt_classes(("openmed.training.no_such_package",)) == ()
    assert plr.discover_receipt_classes(("no_such_top_level_package.child",)) == ()


def test_unregistered_instance_is_refused() -> None:
    class UnregisteredReceipt:
        pass

    with pytest.raises(PolicyReceiptError) as caught:
        plr.project_private_learning_receipt(UnregisteredReceipt())
    assert caught.value.reason_code == "projection_missing"


# --- projection content ----------------------------------------------------


def test_round_status_projection_is_value_free_and_references_digests() -> None:
    status = _status()
    envelope = plr.project_round_status(status)

    assert envelope.receipt_type == plr.ROUND_STATUS_RECEIPT_TYPE
    assert envelope.decision == "promoted"
    assert envelope.source_schema == status.schema_version
    assert envelope.counts == {
        "completed_participants": 7,
        "minimum_group_size": 5,
        "participants": 8,
    }
    assert envelope.count_bands == {"completion": "half_or_more"}
    assert envelope.flags == {"counts_suppressed": False}
    aggregates = [ref for ref in envelope.evidence if ref.evidence_type == "aggregate"]
    assert [ref.digest for ref in aggregates] == sorted(AGGREGATES)
    assert all(ref.kind == "digest" for ref in envelope.evidence)
    (source,) = [
        ref for ref in envelope.evidence if ref.evidence_type == "round_status"
    ]
    assert source.evidence_schema == status.schema_version


def test_suppressed_counts_stay_suppressed() -> None:
    envelope = plr.project_round_status(
        _status(participant_count=3, completed_participant_count=1)
    )

    assert "participants" not in envelope.counts
    assert "completed_participants" not in envelope.counts
    assert envelope.flags == {"counts_suppressed": True}


def test_aborted_round_carries_its_reason_code() -> None:
    envelope = plr.project_round_status(SYNTHETIC_RECEIPTS[FederatedRoundStatus][2]())

    assert envelope.decision == "aborted"
    assert envelope.reason_codes == ("quorum_not_met",)


def test_metric_projection_never_carries_the_value() -> None:
    released = plr.project_aggregate_metric(_metric())
    suppressed = plr.project_aggregate_metric(_metric(participants=3))

    assert released.decision == "released"
    assert suppressed.decision == "suppressed"
    assert suppressed.reason_codes == ("below_minimum_group_size",)
    assert released.policy is not None
    assert released.policy.policy_id == "threshold_only"
    for envelope in (released, suppressed):
        text = envelope.to_json()
        for value in ("7.25", "6.8", "7.7", "0.9", "10.0"):
            assert value not in text


def test_sentinel_scan_finds_no_forbidden_markers_or_fields() -> None:
    markers = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]
    fields = [case.field for case in FORBIDDEN_FIELD_CASES]

    for envelope in _all_projected():
        text = envelope.to_json()
        assert all(marker not in text for marker in markers)
        assert all(f'"{field}"' not in text for field in fields)


def _identifier_sentinels() -> list[str]:
    _, (holder, _) = _ledger()
    values = [
        *SITE_REFS,
        *PARTICIPANTS,
        SLICE_ID,
        ACCOUNTANT_CONTEXT,
        HOLDER_LABEL,
        LEDGER_ID,
        str(POLICY_VERSION),
        holder.values["participant_handle"],
        *holder.salts.values(),
    ]
    for tree_receipt in (_inclusion(), _exclusion()):
        leaves = (
            (tree_receipt.leaf,)
            if isinstance(tree_receipt, AggregateInclusionReceipt)
            else (tree_receipt.left, tree_receipt.right)
        )
        for leaf in leaves:
            if leaf is not None:
                values.extend((leaf.key, leaf.update_digest, *leaf.path))
        if isinstance(tree_receipt, AggregateExclusionReceipt):
            values.append(tree_receipt.key)
    return values


def test_v4_2_projections_carry_no_identifier_or_float() -> None:
    identifiers = _identifier_sentinels()
    floats = [repr(value) for value in (*EPSILONS, DELTA)]

    for envelope in _all_projected():
        text = envelope.to_json()
        for value in identifiers:
            assert value not in text
        for value in floats:
            assert value not in text


def test_float_sentinels_would_be_detected_in_the_source_records() -> None:
    # Negative control: the sentinels really are in the projected records, so
    # the scan above would catch a projection that copied them.
    assert repr(EPSILONS[0]) in _site_budget().to_json()
    assert SITE_REFS[0] in _site_budget().to_json()
    disclosure = json.dumps(_disclosure().to_dict())
    for value in (repr(EPSILONS[2]), repr(DELTA), SLICE_ID, ACCOUNTANT_CONTEXT):
        assert value in disclosure
    assert PARTICIPANTS[1] in json.dumps(_dp_share().to_dict())


def test_site_budget_projection_counts_sites_and_references_the_receipt() -> None:
    receipt = _site_budget()
    envelope = plr.project_site_budget(receipt)

    assert envelope.receipt_type == plr.SITE_BUDGET_RECEIPT_TYPE
    assert envelope.decision == "reserved"
    assert envelope.source_schema == "openmed.training.federated.site_budget_receipt.v1"
    assert envelope.reason_codes == ("reserved",)
    assert envelope.counts == {"ledger_sequence": 1, "round_index": 7, "sites": 3}
    assert envelope.digests == {
        "ledger_entry": receipt.digest,
        "round": receipt.round_ref,
    }
    (source,) = envelope.evidence
    assert source.evidence_type == "site_budget_receipt"
    assert source.digest == (
        "sha256:" + hashlib.sha256(receipt.to_json().encode()).hexdigest()
    )


def test_refused_site_budget_keeps_every_reason_and_the_chain_link() -> None:
    receipt = _refused_site_budget()
    envelope = plr.project_site_budget(receipt)

    assert envelope.decision == "refused"
    assert envelope.reason_codes == (
        "epsilon_exceeds_ceiling",
        "not_charged",
        "site_refused",
    )
    assert envelope.digests["previous_ledger_entry"] == receipt.previous_digest
    assert envelope.counts["ledger_sequence"] == 2


def test_site_budget_epsilon_changes_only_the_source_digest() -> None:
    base = _site_budget()
    shifted = SiteBudgetReceipt(
        sequence=base.sequence,
        event=base.event,
        round_ref=base.round_ref,
        round_index=base.round_index,
        entries=tuple(
            SiteBudgetReceiptEntry(entry.site_ref, entry.epsilon * 2, entry.reason)
            for entry in base.entries
        ),
        refusal_code=None,
        previous_digest=None,
    )
    first = plr.project_site_budget(base).to_dict()
    second = plr.project_site_budget(shifted).to_dict()

    assert first["evidence"] != second["evidence"]
    assert first["digests"]["ledger_entry"] != second["digests"]["ledger_entry"]
    for member in ("counts", "decision", "reason_codes", "labels", "flags"):
        assert first[member] == second[member]


def test_metric_disclosure_projection_keeps_privacy_parameters_out() -> None:
    receipt = _disclosure()
    envelope = plr.project_metric_disclosure(receipt)

    assert envelope.decision == "released"
    assert envelope.reason_codes == ()
    assert envelope.policy is not None
    assert (envelope.policy.policy_id, envelope.policy.version) == ("laplace", "v1")
    assert envelope.counts == {"ledger_sequence": 3, "sites": 3}
    assert envelope.labels == {
        "disclosure_control": "private_aggregate_release",
        "formal_privacy_claim": "differential_privacy",
        "metric_id": "bounded_utility_mean",
        "privacy_unit": "patient",
    }
    assert envelope.flags == {
        "limitation.floating_point_noise": True,
        "limitation.group_size_metadata_uses_exact_counts": True,
        "limitation.slice_overlap_not_audited": True,
        "privacy_budget_charged": True,
        "test_only": False,
    }
    assert set(envelope.digests) == {
        "drift_report",
        "ledger_entry",
        "population",
        "query",
    }
    (source,) = envelope.evidence
    assert source.evidence_type == "metric_disclosure_receipt"
    assert source.evidence_schema == receipt.schema_version


def test_threshold_only_disclosure_carries_no_formal_claim() -> None:
    released = plr.project_metric_disclosure(_disclosure(private=False))
    suppressed = plr.project_metric_disclosure(
        _disclosure(private=False, suppressed=True)
    )

    assert "formal_privacy_claim" not in released.labels
    assert released.flags["privacy_budget_charged"] is False
    assert released.flags["limitation.no_formal_privacy_guarantee"] is True
    assert "drift_report" not in released.digests
    assert suppressed.decision == "suppressed"
    assert suppressed.reason_codes == ("suppressed_small_group",)


def test_materialization_projection_lists_generation_digests() -> None:
    receipt = _materialization()
    envelope = plr.project_adapter_materialization(receipt)

    assert envelope.decision == "activated"
    assert envelope.counts == {"checks_passed": 2}
    assert envelope.digests["generation"] == "sha256:" + receipt.generation_id
    assert envelope.digests["previous_generation"] == (
        "sha256:" + receipt.previous_generation_id
    )
    assert envelope.digests["candidate"] == receipt.candidate_digest
    assert envelope.flags == {"clinically_qualified": False, "uploaded": False}
    rollback = plr.project_adapter_materialization(_materialization(rollback=True))
    assert rollback.decision == "rolled_back"
    assert rollback.digests["generation"] == envelope.digests["previous_generation"]
    first = plr.project_adapter_materialization(_first_materialization())
    assert "previous_generation" not in first.digests


def test_aggregate_receipts_project_only_the_commitment() -> None:
    tree = _tree()
    inclusion = _inclusion()
    exclusion = _exclusion()
    # The synthetic receipts are real proofs against the published commitment
    # (the verifiers raise on a bad proof).
    verify_inclusion_receipt(
        inclusion,
        commitment=tree.commitment,
        participant_id=PARTICIPANTS[0],
        update_digest=_UPDATES[PARTICIPANTS[0]],
    )
    verify_exclusion_receipt(
        exclusion, commitment=tree.commitment, participant_id=_EXCLUDED
    )

    included = plr.project_aggregate_inclusion(inclusion)
    excluded = plr.project_aggregate_exclusion(exclusion)

    assert (included.decision, excluded.decision) == ("included", "excluded")
    for envelope in (included, excluded):
        assert envelope.digests == {"commitment": tree.commitment.digest}
        commitment_refs = [
            ref
            for ref in envelope.evidence
            if ref.evidence_type == "aggregate_commitment"
        ]
        assert [ref.digest for ref in commitment_refs] == [tree.commitment.digest]
    assert included.counts == {}
    expected = sum(item is not None for item in (exclusion.left, exclusion.right))
    assert excluded.counts == {"neighbours": expected}


def test_dp_share_projection_does_not_digest_the_pseudonym_record() -> None:
    receipt = _dp_share()
    envelope = plr.project_dp_noise_share(receipt)

    assert envelope.decision == "share_added"
    assert envelope.flags == {"test_randomness": False}
    assert [ref.evidence_type for ref in envelope.evidence] == ["dp_mechanism"]
    assert [ref.digest for ref in envelope.evidence] == [receipt.mechanism_digest]
    # Two clients' shares for the same mechanism project to the same envelope.
    other = FederatedDpShareReceipt(
        mechanism_digest=receipt.mechanism_digest,
        participant_id=PARTICIPANTS[2],
        test_randomness=False,
    )
    assert plr.project_dp_noise_share(other) == envelope
    assert receipt.digest not in envelope.to_json()
    test_share = plr.project_dp_noise_share(_dp_share(test_randomness=True))
    assert test_share.flags == {"test_randomness": True}


def test_contribution_projection_is_the_public_ledger_entry() -> None:
    ledger, receipts = _ledger()
    public = ledger.public_ledger()
    assert verify_ledger(public).valid
    public_digests = [entry.entry_digest for entry in public.entries]

    envelopes = [plr.project_contribution(receipt) for receipt in receipts]

    for receipt, envelope in zip(receipts, envelopes):
        assert envelope.decision == "recorded"
        assert envelope.counts == {"ledger_sequence": receipt.sequence}
        assert envelope.digests == {"ledger_entry": receipt.entry_digest}
        assert envelope.digests["ledger_entry"] in public_digests
        text = envelope.to_json()
        for value in receipt.values.values():
            if isinstance(value, str):
                assert value not in text
        assert "participant" not in text
        assert "reviewer" not in text
    # A participant and a reviewer entry differ only in ledger position.
    first, second = (envelope.to_dict() for envelope in envelopes)
    assert {key for key in first if first[key] != second[key]} == {
        "counts",
        "digests",
        "evidence",
    }


# --- determinism -----------------------------------------------------------


def test_projection_is_byte_stable_across_input_orderings() -> None:
    forward = plr.project_round_status(_status(AGGREGATES))
    backward = plr.project_round_status(_status(tuple(reversed(AGGREGATES))))

    assert forward.canonical_bytes() == backward.canonical_bytes()
    assert forward.receipt_digest == backward.receipt_digest


_SUBPROCESS_SCRIPT = textwrap.dedent(
    """
    from openmed.compliance.assurance import private_learning_receipts as plr
    from openmed.training.federated_round import FederatedRoundState
    from openmed.training.federated_status import build_federated_round_status

    status = build_federated_round_status(
        state=FederatedRoundState.PROMOTED,
        participant_count=8,
        completed_participant_count=7,
        required_quorum=6,
        aggregate_digest_refs=("sha256:" + "b" * 64, "sha256:" + "a" * 64),
    )
    print(plr.project_round_status(status).to_json())
    """
)


def test_projection_is_byte_stable_across_runs() -> None:
    outputs = set()
    for seed in ("0", "1"):
        environment = {**os.environ, "PYTHONHASHSEED": seed}
        environment.pop("HF_TOKEN", None)
        result = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_SCRIPT],
            capture_output=True,
            check=True,
            cwd=ROOT,
            env=environment,
            text=True,
        )
        outputs.add(result.stdout)

    assert len(outputs) == 1
    assert json.loads(outputs.pop()) == plr.project_round_status(_status()).to_dict()


_ALL_PROJECTIONS_SCRIPT = textwrap.dedent(
    """
    import importlib
    import json
    import warnings

    warnings.simplefilter("ignore")
    from openmed.compliance.assurance import private_learning_receipts as plr

    tests = importlib.import_module(
        "tests.unit.compliance.assurance.test_private_learning_receipts"
    )
    print(
        json.dumps(
            [
                plr.project_private_learning_receipt(build()).to_dict()
                for builders in tests.SYNTHETIC_RECEIPTS.values()
                for build in builders
            ],
            sort_keys=True,
        )
    )
    """
)


def test_every_projection_is_byte_stable_across_runs() -> None:
    # Covers the projections whose source records hold floats and sets.
    outputs = set()
    for seed in ("0", "1"):
        environment = {**os.environ, "PYTHONHASHSEED": seed}
        environment.pop("HF_TOKEN", None)
        result = subprocess.run(
            [sys.executable, "-c", _ALL_PROJECTIONS_SCRIPT],
            capture_output=True,
            check=True,
            cwd=ROOT,
            env=environment,
            text=True,
        )
        outputs.add(result.stdout)

    assert len(outputs) == 1
    assert json.loads(outputs.pop()) == [
        envelope.to_dict() for envelope in _all_projected()
    ]


def test_module_declares_the_private_learning_stability_literal() -> None:
    declared = read_module_stability(plr.__file__)

    assert declared == {
        "level": "experimental",
        "feature": "private_learning",
        "ga_target": "7.0",
    }
