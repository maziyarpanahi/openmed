"""The real checkpoint lineage graph drives the consent-withdrawal assessor.

``assess_withdrawal_impact`` reads lineage through its ``LineageNode``
protocol. These tests use :class:`CheckpointLineageGraph` and its nodes
instead of a test double, so a change to either side that breaks the
contract fails here.
"""

from __future__ import annotations

import hashlib

import pytest

from openmed.compliance.governance.consent_withdrawal import (
    ConsentWithdrawalRegister,
    LineageNode,
    RemediationClass,
    RoundContribution,
    WithdrawalEvidence,
    assess_withdrawal_impact,
)
from openmed.training.federated.checkpoint_lineage import (
    CheckpointLineageGraph,
    CheckpointLineageNode,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)


def _ref(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


SITE = _ref("site-a")
BASE = CheckpointLineageNode(_ref("base"), "base_model")
R1 = CheckpointLineageNode(_ref("round-1"), "round_manifest", (BASE.digest,))
AGG1 = CheckpointLineageNode(_ref("aggregate-1"), "aggregate", (R1.digest,))
AD1 = CheckpointLineageNode(_ref("adapter-1"), "released_adapter", (AGG1.digest,))
R2 = CheckpointLineageNode(_ref("round-2"), "round_manifest", (AD1.digest,))
AGG2 = CheckpointLineageNode(_ref("aggregate-2"), "aggregate", (R2.digest,))
AD2 = CheckpointLineageNode(_ref("adapter-2"), "released_adapter", (AGG2.digest,))
GRAPH = CheckpointLineageGraph((AD2, AGG2, R2, AD1, AGG1, R1, BASE))


def _tombstone():
    register = ConsentWithdrawalRegister()
    return register.record(
        site_ref=SITE, consent_scope="private-training:deid", effective_round=5
    )


def test_lineage_nodes_satisfy_the_withdrawal_protocol() -> None:
    assert all(isinstance(node, LineageNode) for node in GRAPH)
    assert len(GRAPH) == 7
    assert tuple(GRAPH) == GRAPH.nodes


def test_the_graph_itself_is_a_lineage_input() -> None:
    contributions = [RoundContribution(R1.digest, SITE, 1)]

    from_graph = assess_withdrawal_impact(
        _tombstone(), contributions=contributions, lineage=GRAPH
    )
    from_nodes = assess_withdrawal_impact(
        _tombstone(), contributions=contributions, lineage=GRAPH.nodes
    )

    assert from_graph == from_nodes
    assert from_graph.remediation is RemediationClass.RETRAIN
    assert WithdrawalEvidence.AFFECTED_ARTIFACT_REUSED_DOWNSTREAM in (
        from_graph.evidence
    )
    affected = dict(from_graph.affected_digests or {})
    assert affected["released_adapter"] == tuple(sorted((AD1.digest, AD2.digest)))
    assert from_graph.restart_digests == (BASE.digest,)


def test_terminal_graph_contribution_needs_adapter_removal_only() -> None:
    graph = CheckpointLineageGraph((BASE, R1, AGG1, AD1))

    report = assess_withdrawal_impact(
        _tombstone(),
        contributions=[RoundContribution(R1.digest, SITE, 1)],
        lineage=graph,
    )

    assert report.remediation is RemediationClass.ADAPTER_REMOVAL


def test_an_object_that_is_not_lineage_stays_unsupported() -> None:
    # Negative control: before the graph was iterable, passing it here gave
    # this same fail-closed answer, so the tests above can detect a regression.
    report = assess_withdrawal_impact(
        _tombstone(),
        contributions=[RoundContribution(R1.digest, SITE, 1)],
        lineage=object(),  # type: ignore[arg-type]
    )

    assert report.remediation is RemediationClass.UNSUPPORTED
    assert WithdrawalEvidence.LINEAGE_INVALID in report.evidence


def test_a_graph_missing_the_contributed_round_is_incomplete() -> None:
    graph = CheckpointLineageGraph((BASE,))

    report = assess_withdrawal_impact(
        _tombstone(),
        contributions=[RoundContribution(R1.digest, SITE, 1)],
        lineage=graph,
    )

    assert report.remediation is RemediationClass.UNSUPPORTED
    assert WithdrawalEvidence.LINEAGE_INCOMPLETE in report.evidence
