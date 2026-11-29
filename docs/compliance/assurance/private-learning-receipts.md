# Private-learning receipt projections

Private learning (experimental `openmed[federated]`) records each outcome in a
small value-free class of its own. `openmed.compliance.assurance.private_learning_receipts`
maps every such class to one canonical
[`PolicyReceipt`](../../api/policy-receipts.md), so the shared receipt verifier
and other evidence packets understand them without a private-learning-specific
shape.

## What a projection carries

A projection is a pure function of the record. It carries:

- controlled reason codes and labels (for example a round state or a quorum
  status);
- counts that the record already released, or count bands for counts below the
  minimum group size;
- digests, as digest-kind `EvidenceRef` values; and
- schema identifiers: `source_schema` names the record's schema and the record
  itself is referenced by the SHA-256 of its byte-stable JSON.

It never carries site or client identities, per-site metrics, metric values,
paths, endpoints or free text. The envelope is unsigned; sign it with a
caller-supplied key when it leaves the process.

| Record | `receipt_type` | `decision` |
| --- | --- | --- |
| `openmed.training.federated_status.FederatedRoundStatus` | `private_learning.round_status` | the round state (`promoted`, `held`, `aborted`, ...) |
| `openmed.training.federated_metrics.FederatedMetricEnvelope` | `private_learning.aggregate_metric_release` | `released` or `suppressed` |

```python
from openmed.compliance.assurance.private_learning_receipts import (
    project_private_learning_receipt,
)

envelope = project_private_learning_receipt(round_status)
signed = envelope.sign(caller_key, key_id="assurance-2026-11")
```

Importing the module also registers each projection in the process-wide
registry, so `openmed.core.schemas.project_policy_receipt(record)` works too.

## Conformance

`discover_receipt_classes()` imports every module of `openmed.training.federated`
and `openmed.compliance.governance` and returns the public classes whose name
ends in `Receipt`, skipping `typing.Protocol` interfaces that only describe a
receipt another module supplies. `missing_receipt_projections()` names each one
that has neither a registered projection nor a `to_policy_receipt()` method,
and `tests/unit/compliance/assurance/test_private_learning_receipts.py` fails
on any of them. A package that is not installed is skipped.

A new receipt class therefore lands with its projection: add a projection
function to this module, register it with
`register_private_learning_projection`, and add a synthetic instance to the
test's `SYNTHETIC_RECEIPTS` table so the projection is validated against the
`policy_receipt` schema and scanned for the private-learning forbidden-field
sentinels.
