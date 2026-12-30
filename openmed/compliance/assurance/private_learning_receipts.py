"""Project private-learning receipts onto the canonical PolicyReceipt envelope.

Private learning records its outcomes in its own small, value-free classes:
round status summaries, aggregate metric envelopes, site budget ledger events,
metric disclosures, adapter materializations, aggregate inclusion and
exclusion proofs, distributed DP noise shares and contribution ledger entries.
Each class keeps its shape; this module maps it to one
:class:`~openmed.core.schemas.policy_receipt.PolicyReceipt` so a shared
verifier understands it.

A projection carries controlled reason codes, counts or count bands, digests,
controlled labels and schema identifiers only. The projected record itself is
referenced through a digest-kind
:class:`~openmed.core.schemas.evidence_ref.EvidenceRef` over its byte-stable
JSON, never copied. Floats, such as an epsilon or a delta, never enter the
envelope: they stay in the record and are bound only through that digest.
Two records are referenced differently. A DP noise share receipt holds only a
mechanism digest besides the client's round pseudonym, so an unkeyed digest of
it could be matched against a roster; it is referenced through its mechanism
digest. A contribution receipt is private to its holder, so it is referenced
through the public ledger entry it was appended as. Projections are pure
functions of the record, so the envelope bytes do not depend on the run or on
input ordering.

Receipt classes in ``openmed.training.federated`` and
``openmed.compliance.governance`` are discovered by name (public classes whose
name ends in ``Receipt``); :func:`missing_receipt_projections` lists those with
neither a registered projection nor a ``to_policy_receipt()`` method, and the
conformance test fails on any of them. Packages that are not installed yet are
skipped.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import pkgutil
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

from openmed.compliance.governance.contribution_ledger import (
    CONTRIBUTION_LEDGER_SCHEMA,
    ContributionReceipt,
)
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.policy_receipt import (
    POLICY_RECEIPT_PROJECTIONS,
    PolicyReceipt,
    PolicyReceiptProjection,
    PolicyReceiptProjectionRegistry,
    ReceiptPolicy,
    SupportsPolicyReceipt,
)
from openmed.training.federated.adapter_materializer import (
    FederatedMaterializationReceipt,
)
from openmed.training.federated.aggregate_commitment import (
    AGGREGATE_COMMITMENT_SCHEMA_VERSION,
    AggregateExclusionReceipt,
    AggregateInclusionReceipt,
)
from openmed.training.federated.dp_mechanism import (
    FEDERATED_DP_SHARE_RECEIPT_SCHEMA_VERSION,
    FederatedDpShareReceipt,
)
from openmed.training.federated.metric_disclosure import MetricDisclosureReceipt
from openmed.training.federated.site_budget import (
    SITE_BUDGET_RECEIPT_SCHEMA_VERSION,
    SiteBudgetReceipt,
)
from openmed.training.federated_metrics import (
    FederatedMetricEnvelope,
    FederatedParticipantCountBand,
)
from openmed.training.federated_status import FederatedRoundStatus

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

PRIVATE_LEARNING_RECEIPT_PACKAGES: Final = (
    "openmed.training.federated",
    "openmed.compliance.governance",
)
RECEIPT_CLASS_SUFFIX: Final = "Receipt"

ROUND_STATUS_RECEIPT_TYPE: Final = "private_learning.round_status"
AGGREGATE_METRIC_RECEIPT_TYPE: Final = "private_learning.aggregate_metric_release"
SITE_BUDGET_RECEIPT_TYPE: Final = "private_learning.site_budget"
METRIC_DISCLOSURE_RECEIPT_TYPE: Final = "private_learning.metric_disclosure"
ADAPTER_MATERIALIZATION_RECEIPT_TYPE: Final = "private_learning.adapter_materialization"
AGGREGATE_INCLUSION_RECEIPT_TYPE: Final = "private_learning.aggregate_inclusion"
AGGREGATE_EXCLUSION_RECEIPT_TYPE: Final = "private_learning.aggregate_exclusion"
DP_NOISE_SHARE_RECEIPT_TYPE: Final = "private_learning.dp_noise_share"
CONTRIBUTION_RECEIPT_TYPE: Final = "private_learning.contribution"

PRIVATE_LEARNING_RECEIPT_PROJECTIONS: Final = PolicyReceiptProjectionRegistry()
"""Projections for private-learning receipt classes, keyed by exact class."""


def register_private_learning_projection(
    receipt_class: type,
    projection: PolicyReceiptProjection,
) -> PolicyReceiptProjection:
    """Register a private-learning projection.

    The projection is added to :data:`PRIVATE_LEARNING_RECEIPT_PROJECTIONS`
    and, unless the class already has one there, to the process-wide
    :data:`~openmed.core.schemas.policy_receipt.POLICY_RECEIPT_PROJECTIONS`, so
    :func:`~openmed.core.schemas.policy_receipt.project_policy_receipt` resolves
    it too.

    Args:
        receipt_class: The private-learning receipt class.
        projection: Pure function from one instance to a ``PolicyReceipt``.

    Returns:
        ``projection``.
    """

    PRIVATE_LEARNING_RECEIPT_PROJECTIONS.register(receipt_class, projection)
    if POLICY_RECEIPT_PROJECTIONS.projection_for(receipt_class) is None:
        POLICY_RECEIPT_PROJECTIONS.register(receipt_class, projection)
    return projection


def project_private_learning_receipt(receipt: object) -> PolicyReceipt:
    """Project one private-learning receipt onto the canonical envelope.

    Raises:
        PolicyReceiptError: ``projection_missing`` when the exact class has no
            registered projection and no ``to_policy_receipt()`` method.
    """

    return PRIVATE_LEARNING_RECEIPT_PROJECTIONS.project(receipt)


def private_learning_receipt_classes() -> tuple[type, ...]:
    """Return the classes with a registered private-learning projection."""

    return PRIVATE_LEARNING_RECEIPT_PROJECTIONS.registered_classes()


def discover_receipt_classes(
    packages: Iterable[str] = PRIVATE_LEARNING_RECEIPT_PACKAGES,
) -> tuple[type, ...]:
    """Import every module of ``packages`` and return their receipt classes.

    A receipt class is a public class defined in the module whose name ends
    in ``Receipt``. ``typing.Protocol`` classes are interfaces that describe a
    receipt another module supplies, not receipts, and are skipped. A package
    that is not installed is skipped; an import error inside an installed
    package propagates so it cannot hide a class.

    Args:
        packages: Dotted package names to scan.

    Returns:
        Classes ordered by module and qualified name.
    """

    found: dict[tuple[str, str], type] = {}
    for package_name in packages:
        for module in _package_modules(package_name):
            for name, value in vars(module).items():
                if (
                    isinstance(value, type)
                    and value.__module__ == module.__name__
                    and name.endswith(RECEIPT_CLASS_SUFFIX)
                    and not name.startswith("_")
                    and not getattr(value, "_is_protocol", False)
                ):
                    found[(value.__module__, value.__qualname__)] = value
    return tuple(found[key] for key in sorted(found))


def missing_receipt_projections(
    classes: Sequence[type] | None = None,
    *,
    registry: PolicyReceiptProjectionRegistry = PRIVATE_LEARNING_RECEIPT_PROJECTIONS,
) -> tuple[str, ...]:
    """Name every receipt class that cannot be projected.

    Args:
        classes: Classes to check. Defaults to :func:`discover_receipt_classes`.
        registry: Registry to consult.

    Returns:
        ``module.QualName`` of each class with neither a registered projection
        nor a ``to_policy_receipt()`` method, sorted.
    """

    candidates = discover_receipt_classes() if classes is None else tuple(classes)
    missing = [
        f"{item.__module__}.{item.__qualname__}"
        for item in candidates
        if registry.projection_for(item) is None
        and not issubclass(item, SupportsPolicyReceipt)
    ]
    return tuple(sorted(missing))


def _package_modules(package_name: str) -> list[object]:
    try:
        spec = importlib.util.find_spec(package_name)
    except ModuleNotFoundError:
        return []
    if spec is None or spec.submodule_search_locations is None:
        return []
    package = importlib.import_module(package_name)
    modules: list[object] = [package]
    for info in sorted(
        pkgutil.walk_packages(package.__path__, prefix=f"{package_name}."),
        key=lambda item: item.name,
    ):
        modules.append(importlib.import_module(info.name))
    return modules


def _source_ref(evidence_type: str, record_json: str, schema: str) -> EvidenceRef:
    return EvidenceRef.for_bytes(
        evidence_type,
        record_json.encode("utf-8"),
        media_type="application/json",
        evidence_schema=schema,
    )


def _record_ref(
    evidence_type: str, record: Mapping[str, Any], schema: str
) -> EvidenceRef:
    # Compact sorted JSON for records without their own ``to_json()``. It may
    # hold floats, which the RFC 8785 envelope encoder refuses; they are bound
    # here by digest only.
    text = json.dumps(
        record,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return _source_ref(evidence_type, text, schema)


def _digests(**values: str | None) -> dict[str, str]:
    return {name: value for name, value in values.items() if value is not None}


# ---------------------------------------------------------------------------
# Projections for private-learning receipts already on master
# ---------------------------------------------------------------------------


def project_round_status(status: FederatedRoundStatus) -> PolicyReceipt:
    """Project a federated round status summary.

    Exact participant counts appear only when the summary released them
    (at or above the minimum group size); suppressed counts stay absent and
    ``counts_suppressed`` is set. Aggregate digests become digest-kind
    evidence references.
    """

    counts = {"minimum_group_size": status.minimum_group_size}
    if status.participant_count is not None:
        counts["participants"] = status.participant_count
    if status.completed_participant_count is not None:
        counts["completed_participants"] = status.completed_participant_count
    reason_codes = () if status.reason_code is None else (status.reason_code.value,)
    evidence = [
        EvidenceRef.for_digest("aggregate", digest)
        for digest in status.aggregate_digest_refs
    ]
    evidence.append(
        _source_ref("round_status", status.to_json(), status.schema_version)
    )
    return PolicyReceipt(
        receipt_type=ROUND_STATUS_RECEIPT_TYPE,
        decision=status.state.value,
        source_schema=status.schema_version,
        reason_codes=reason_codes,
        counts=counts,
        count_bands={"completion": status.completion_band.value},
        labels={"quorum_status": status.quorum_status.value},
        flags={"counts_suppressed": status.participant_count is None},
        evidence=tuple(evidence),
    )


def project_aggregate_metric(envelope: FederatedMetricEnvelope) -> PolicyReceipt:
    """Project an aggregate metric envelope without its value.

    The receipt records that the metric was released or suppressed, under
    which privacy mechanism and participant band; the value, bounds and
    uncertainty stay in the envelope, which is referenced by digest.
    """

    suppressed = (
        envelope.participant_count_band is FederatedParticipantCountBand.SUPPRESSED
    )
    return PolicyReceipt(
        receipt_type=AGGREGATE_METRIC_RECEIPT_TYPE,
        decision="suppressed" if suppressed else "released",
        source_schema=envelope.schema_version,
        policy=ReceiptPolicy(
            policy_id=envelope.privacy_mechanism.value,
            version=envelope.privacy_mechanism_version,
        ),
        reason_codes=("below_minimum_group_size",) if suppressed else (),
        counts={"minimum_group_size": envelope.minimum_group_size},
        count_bands={"participants": envelope.participant_count_band.value},
        labels={
            "metric_id": envelope.metric_id,
            "metric_kind": envelope.metric_kind.value,
            "uncertainty_method": envelope.uncertainty_method.value,
        },
        evidence=(
            _source_ref(
                "aggregate_metric", envelope.to_json(), envelope.schema_version
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Projections for the v4.2 experimental receipts
# ---------------------------------------------------------------------------


def project_site_budget(receipt: SiteBudgetReceipt) -> PolicyReceipt:
    """Project one site budget ledger event.

    The event is the decision; the per-site reason codes and the round-level
    refusal code are the reason codes. Opaque site references and every
    reserved, consumed or returned epsilon stay in the receipt, which is
    referenced by digest; only the number of sites is counted.
    """

    reasons = {entry.reason.value for entry in receipt.entries}
    if receipt.refusal_code is not None:
        reasons.add(receipt.refusal_code.value)
    return PolicyReceipt(
        receipt_type=SITE_BUDGET_RECEIPT_TYPE,
        decision=receipt.event.value,
        source_schema=SITE_BUDGET_RECEIPT_SCHEMA_VERSION,
        reason_codes=tuple(reasons),
        counts={
            "ledger_sequence": receipt.sequence,
            "round_index": receipt.round_index,
            "sites": len(receipt.entries),
        },
        digests=_digests(
            ledger_entry=receipt.digest,
            previous_ledger_entry=receipt.previous_digest,
            round=receipt.round_ref,
        ),
        evidence=(
            _source_ref(
                "site_budget_receipt",
                receipt.to_json(),
                SITE_BUDGET_RECEIPT_SCHEMA_VERSION,
            ),
        ),
    )


def project_metric_disclosure(receipt: MetricDisclosureReceipt) -> PolicyReceipt:
    """Project one metric disclosure receipt without its privacy parameters.

    The receipt records whether the metric was released or suppressed, under
    which mechanism, control and privacy unit, and with which limitations.
    The slice identifier, the accountant context and the epsilon and delta
    charged stay in the receipt, which is referenced by digest.
    """

    flags = {
        "privacy_budget_charged": receipt.epsilon is not None,
        "test_only": receipt.test_only,
    }
    flags.update({f"limitation.{item.value}": True for item in receipt.limitations})
    labels = {
        "disclosure_control": receipt.disclosure_control.value,
        "metric_id": receipt.metric_id,
        "privacy_unit": receipt.privacy_unit.value,
    }
    if receipt.formal_privacy_claim is not None:
        labels["formal_privacy_claim"] = receipt.formal_privacy_claim
    return PolicyReceipt(
        receipt_type=METRIC_DISCLOSURE_RECEIPT_TYPE,
        decision="suppressed" if receipt.suppressed else "released",
        source_schema=receipt.schema_version,
        policy=ReceiptPolicy(
            policy_id=receipt.privacy_mechanism.value,
            version=receipt.privacy_mechanism_version,
        ),
        reason_codes=("suppressed_small_group",) if receipt.suppressed else (),
        counts={
            "ledger_sequence": receipt.ledger_sequence,
            "sites": receipt.site_count,
        },
        digests=_digests(
            drift_report=receipt.drift_report_digest,
            ledger_entry=receipt.ledger_entry_digest,
            population=receipt.population_digest,
            query=receipt.query_digest,
        ),
        labels=labels,
        flags=flags,
        evidence=(
            _record_ref(
                "metric_disclosure_receipt",
                receipt.to_dict(),
                receipt.schema_version,
            ),
        ),
    )


def project_adapter_materialization(
    receipt: FederatedMaterializationReceipt,
) -> PolicyReceipt:
    """Project the apply or rollback of a federated adapter on one site.

    Generation identifiers are SHA-256 hex digests and appear as ``sha256:``
    digests next to the candidate, decision, base-model and round digests.
    The flags restate that materializing uploads nothing and qualifies
    nothing clinically.
    """

    previous = receipt.previous_generation_id
    return PolicyReceipt(
        receipt_type=ADAPTER_MATERIALIZATION_RECEIPT_TYPE,
        decision=receipt.outcome.value,
        source_schema=receipt.schema_version,
        counts={"checks_passed": receipt.checks_passed},
        digests=_digests(
            base_model=receipt.base_model_digest,
            candidate=receipt.candidate_digest,
            decision=receipt.decision_id,
            generation="sha256:" + receipt.generation_id,
            previous_generation=None if previous is None else "sha256:" + previous,
            round_manifest=receipt.round_manifest_digest,
        ),
        flags={"clinically_qualified": False, "uploaded": False},
        evidence=(
            _source_ref(
                "materialization_receipt", receipt.to_json(), receipt.schema_version
            ),
        ),
    )


def _commitment_ref(commitment_digest: str) -> EvidenceRef:
    return EvidenceRef.for_digest(
        "aggregate_commitment",
        commitment_digest,
        evidence_schema=AGGREGATE_COMMITMENT_SCHEMA_VERSION,
    )


def project_aggregate_inclusion(receipt: AggregateInclusionReceipt) -> PolicyReceipt:
    """Project an aggregate inclusion receipt without its leaf.

    The blinded participant key, the masked-update digest, the leaf position
    and the audit path stay in the receipt, which is referenced by digest. The
    projection does not re-verify the path; use
    :func:`~openmed.training.federated.aggregate_commitment.verify_inclusion_receipt`
    with the published commitment for that.
    """

    return PolicyReceipt(
        receipt_type=AGGREGATE_INCLUSION_RECEIPT_TYPE,
        decision="included",
        source_schema=receipt.schema_version,
        digests={"commitment": receipt.commitment_digest},
        evidence=(
            _commitment_ref(receipt.commitment_digest),
            _source_ref(
                "aggregate_inclusion_receipt",
                receipt.to_json(),
                receipt.schema_version,
            ),
        ),
    )


def project_aggregate_exclusion(receipt: AggregateExclusionReceipt) -> PolicyReceipt:
    """Project an aggregate exclusion receipt without its key or neighbours.

    Only the number of neighbour leaves is counted; the blinded key and the
    neighbours' keys, digests and paths stay in the receipt, which is
    referenced by digest. Verify it with
    :func:`~openmed.training.federated.aggregate_commitment.verify_exclusion_receipt`.
    """

    neighbours = sum(item is not None for item in (receipt.left, receipt.right))
    return PolicyReceipt(
        receipt_type=AGGREGATE_EXCLUSION_RECEIPT_TYPE,
        decision="excluded",
        source_schema=receipt.schema_version,
        counts={"neighbours": neighbours},
        digests={"commitment": receipt.commitment_digest},
        evidence=(
            _commitment_ref(receipt.commitment_digest),
            _source_ref(
                "aggregate_exclusion_receipt",
                receipt.to_json(),
                receipt.schema_version,
            ),
        ),
    )


def project_dp_noise_share(receipt: FederatedDpShareReceipt) -> PolicyReceipt:
    """Project a client's note that it added its distributed noise share.

    The client's round pseudonym is the only other member of the receipt, so
    the receipt is not digested: an unkeyed digest of it could be matched
    against a known roster. The envelope references the mechanism by digest
    and records whether the share came from a test-only randomness source.
    """

    return PolicyReceipt(
        receipt_type=DP_NOISE_SHARE_RECEIPT_TYPE,
        decision="share_added",
        source_schema=FEDERATED_DP_SHARE_RECEIPT_SCHEMA_VERSION,
        digests={"mechanism": receipt.mechanism_digest},
        flags={"test_randomness": receipt.test_randomness},
        evidence=(EvidenceRef.for_digest("dp_mechanism", receipt.mechanism_digest),),
    )


def project_contribution(receipt: ContributionReceipt) -> PolicyReceipt:
    """Project a holder's contribution receipt as its public ledger entry.

    The holder receipt carries every committed value and its salt, so none
    of them, not even the role or policy version, enter the envelope, and the
    holder record is not digested. The envelope references the public ledger
    entry digest and sequence, which
    :func:`~openmed.compliance.governance.contribution_ledger.verify_ledger`
    checks, so entries stay unlinkable. Disclose fields with
    :meth:`~openmed.compliance.governance.contribution_ledger.ContributionReceipt.disclose`.
    """

    return PolicyReceipt(
        receipt_type=CONTRIBUTION_RECEIPT_TYPE,
        decision="recorded",
        source_schema=CONTRIBUTION_LEDGER_SCHEMA,
        counts={"ledger_sequence": receipt.sequence},
        digests={"ledger_entry": receipt.entry_digest},
        evidence=(
            EvidenceRef.for_digest(
                "contribution_ledger_entry",
                receipt.entry_digest,
                evidence_schema=CONTRIBUTION_LEDGER_SCHEMA,
            ),
        ),
    )


register_private_learning_projection(FederatedRoundStatus, project_round_status)
register_private_learning_projection(FederatedMetricEnvelope, project_aggregate_metric)
register_private_learning_projection(SiteBudgetReceipt, project_site_budget)
register_private_learning_projection(MetricDisclosureReceipt, project_metric_disclosure)
register_private_learning_projection(
    FederatedMaterializationReceipt, project_adapter_materialization
)
register_private_learning_projection(
    AggregateInclusionReceipt, project_aggregate_inclusion
)
register_private_learning_projection(
    AggregateExclusionReceipt, project_aggregate_exclusion
)
register_private_learning_projection(FederatedDpShareReceipt, project_dp_noise_share)
register_private_learning_projection(ContributionReceipt, project_contribution)


__all__ = [
    "ADAPTER_MATERIALIZATION_RECEIPT_TYPE",
    "AGGREGATE_EXCLUSION_RECEIPT_TYPE",
    "AGGREGATE_INCLUSION_RECEIPT_TYPE",
    "AGGREGATE_METRIC_RECEIPT_TYPE",
    "CONTRIBUTION_RECEIPT_TYPE",
    "DP_NOISE_SHARE_RECEIPT_TYPE",
    "METRIC_DISCLOSURE_RECEIPT_TYPE",
    "PRIVATE_LEARNING_RECEIPT_PACKAGES",
    "PRIVATE_LEARNING_RECEIPT_PROJECTIONS",
    "RECEIPT_CLASS_SUFFIX",
    "ROUND_STATUS_RECEIPT_TYPE",
    "SITE_BUDGET_RECEIPT_TYPE",
    "discover_receipt_classes",
    "missing_receipt_projections",
    "private_learning_receipt_classes",
    "project_adapter_materialization",
    "project_aggregate_exclusion",
    "project_aggregate_inclusion",
    "project_aggregate_metric",
    "project_contribution",
    "project_dp_noise_share",
    "project_metric_disclosure",
    "project_private_learning_receipt",
    "project_round_status",
    "project_site_budget",
    "register_private_learning_projection",
]
