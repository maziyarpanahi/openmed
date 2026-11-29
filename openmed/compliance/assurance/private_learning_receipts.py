"""Project private-learning receipts onto the canonical PolicyReceipt envelope.

Private learning records its outcomes in its own small, value-free classes
(round status summaries, aggregate metric envelopes, and later site budget
reservations, aggregate commitments, adapter applications, accountant
checkpoints and purge receipts). Each class keeps its shape; this module maps
it to one :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt` so a
shared verifier understands it.

A projection carries controlled reason codes, counts or count bands, digests,
controlled labels and schema identifiers only. The projected record itself is
referenced through a digest-kind
:class:`~openmed.core.schemas.evidence_ref.EvidenceRef` over its byte-stable
JSON, never copied. Projections are pure functions of the record, so the
envelope bytes do not depend on the run or on input ordering.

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
import pkgutil
from collections.abc import Iterable, Sequence
from typing import Final

from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.policy_receipt import (
    POLICY_RECEIPT_PROJECTIONS,
    PolicyReceipt,
    PolicyReceiptProjection,
    PolicyReceiptProjectionRegistry,
    ReceiptPolicy,
    SupportsPolicyReceipt,
)
from openmed.training.federated_metrics import (
    FederatedMetricEnvelope,
    FederatedParticipantCountBand,
)
from openmed.training.federated_status import FederatedRoundStatus

PRIVATE_LEARNING_RECEIPT_PACKAGES: Final = (
    "openmed.training.federated",
    "openmed.compliance.governance",
)
RECEIPT_CLASS_SUFFIX: Final = "Receipt"

ROUND_STATUS_RECEIPT_TYPE: Final = "private_learning.round_status"
AGGREGATE_METRIC_RECEIPT_TYPE: Final = "private_learning.aggregate_metric_release"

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


register_private_learning_projection(FederatedRoundStatus, project_round_status)
register_private_learning_projection(FederatedMetricEnvelope, project_aggregate_metric)


__all__ = [
    "AGGREGATE_METRIC_RECEIPT_TYPE",
    "PRIVATE_LEARNING_RECEIPT_PACKAGES",
    "PRIVATE_LEARNING_RECEIPT_PROJECTIONS",
    "RECEIPT_CLASS_SUFFIX",
    "ROUND_STATUS_RECEIPT_TYPE",
    "discover_receipt_classes",
    "missing_receipt_projections",
    "private_learning_receipt_classes",
    "project_aggregate_metric",
    "project_private_learning_receipt",
    "project_round_status",
    "register_private_learning_projection",
]
