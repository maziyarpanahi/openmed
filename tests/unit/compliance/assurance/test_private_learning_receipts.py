"""Conformance tests for private-learning PolicyReceipt projections (#5309)."""

from __future__ import annotations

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
from openmed.core.schemas import load_schema
from openmed.core.schemas.policy_receipt import (
    POLICY_RECEIPT_PROJECTIONS,
    PolicyReceipt,
    PolicyReceiptError,
    PolicyReceiptProjectionRegistry,
    project_policy_receipt,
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
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

ROOT = Path(__file__).resolve().parents[4]
AGGREGATES = ("sha256:" + "b" * 64, "sha256:" + "a" * 64)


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
