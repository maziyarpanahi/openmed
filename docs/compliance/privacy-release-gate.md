# Privacy release-gate aggregation

`openmed.compliance.privacy_gate` combines local risk, policy, evidence, and
dependency gate results into one deterministic release record. It is a
technical release aid, not a compliance certification or clinical decision
guarantee.

## Create a decision

Gate producers should provide a stable identifier, one explicit state, and an
aggregate count. A producer can also provide a SHA-256 fingerprint over its
private finding set:

```python
from openmed.compliance import PrivacyGateResult, aggregate_privacy_gates

record = aggregate_privacy_gates(
    [
        PrivacyGateResult("risk", "blocking", finding_count=1),
        PrivacyGateResult("policy", "warning", finding_count=2),
        PrivacyGateResult("dependency", "waived", waiver_code="reviewed"),
    ]
)
```

The states are deliberately explicit:

| Gate state | Meaning |
|---|---|
| `blocking` | A finding prevents release. |
| `warning` | Release needs review but is not blocked by this gate. |
| `waived` | The gate is acknowledged as waived and remains visible in the record. |

Aggregate precedence is `blocked` when any gate is blocking, `warning` when
there are warnings but no blockers, and `released` when only waived gates
remain. Waived counts are never silently discarded.

## Safe record format

`record.to_dict()` and `record.to_json()` contain the decision, counts for all
three states, sorted gate summaries, per-gate fingerprints, and an aggregate
record fingerprint. They do not contain findings, free-text reasons, source
values, identifiers, or arbitrary metadata. `from_findings` can be used at a
local boundary when a producer has a sized collection; only its length is
retained.

The implementation uses the local Python runtime and stable hashing only. It
performs no network calls and has no telemetry or remote service dependency.

### Paired-fixture preservation check

Use `assess_fixture_preservation` in `openmed.eval.attacks.reid` on aligned,
known original and transformed fixture values. For surrogate pairs, declare
the prefix length and use an identifier format with a terminal check digit.
Pass its aggregate counters in `metrics.fixture_preservation` and set
`ReleaseGate(fixture_preservation_ceiling=...)` to quarantine when any rate is
above the ceiling. Each rate uses its own assessed denominator. A zero
denominator yields no rate for that metric. A passing check requires assessed
pairs for both dates and surrogates. A missing category blocks release even
when all observed rates are within the ceiling. These rates measure directly
observed preservation in the supplied fixture.

One ceiling applies to all three rates, and random surrogates still match by
chance: a uniformly random terminal digit equals the original about one time in
ten, and a prefix of `n` characters from an alphabet of `a` symbols matches
about once in `a**n`. A ceiling of `0.0` therefore quarantines most correct
surrogate generators once the fixture has more than a handful of pairs. Choose
a ceiling above the chance rate for your identifier format and fixture size,
or run date and surrogate fixtures through separate gate evaluations.

### Anchor-based reconstruction check

A per-patient date shift only hides dates while the offset is secret. If an
attacker knows one true date for a patient, such as a published admission
date, the matching shifted date reveals the offset and undoes the patient's
other dates. `reconstruction_attack` in `openmed.eval.attacks` measures this
on evaluator-held data:

- `ShiftedDate(group, role, shifted, original)` is one emitted date with its
  true value. `group` is the shift unit (patient or document key) and `role`
  is a caller label such as `"admission"`.
- `DateAnchor(group, role, true_date)` declares a public fact the attacker is
  assumed to know. Each anchor that matches an emitted date with the same
  group and role implies an offset. The attack applies the most common
  offset to the patient's dates with other roles and counts exact matches.
- `surrogate_pairs` holds aligned `(original, surrogate)` identifiers. A
  prefix is preserved when the first `prefix_length` characters match (6 by
  default, a payment-card issuer prefix). A check digit is assessed only when
  the validator accepts the original (Luhn by default) and is preserved when
  the final characters match.

```python
# Fragment: the evaluator supplies the dates, key, anchor date and pairs.
from openmed.eval.attacks import DateAnchor, reconstruction_attack
from openmed.eval.release_gates import ReleaseGate

result = reconstruction_attack(
    shifted_dates,  # ShiftedDate records from the de-identified output
    anchors=[DateAnchor(patient_key, "admission", known_admission_date)],
    surrogate_pairs=identifier_pairs,
)
report = {"metrics": {"reconstruction_attack": result.to_metric()}}
gate = ReleaseGate(reconstruction_attack_ceiling=0.0).preview(report)
```

`to_metric()` contains counts, rates and two statuses only: no dates,
offsets, keys or identifiers, and the input records hide their values from
`repr`. A patient counts as recovered when the anchor-derived offset
reproduces at least one of its other true dates. Without a matching anchor
the shift part reports `shift_status: "not_assessed"` and its rates are
`null`, never `0`. A check-digit rate is `null` when no original passed the
validator.

`ReleaseGate(reconstruction_attack_ceiling=...)` adds the opt-in
`reconstruction_attack` check, which `evaluate_reconstruction_attack_gate`
also runs on its own. It recomputes each rate from the counts and fails with
`recovery_above_ceiling` when the shift, date, check-digit or prefix rate is
above the ceiling, so a ceiling of `0.0` fails as soon as one shift is
recovered. Like the preservation check it fails closed: missing evidence, or
a shift or surrogate part that was not assessed, reports `not_assessed` and
blocks release. The chance-rate caveat above applies to the surrogate rates.

## Federated update egress approval

A federated model update is a data product that leaves the institution, so
`openmed.training.federated_egress_report` requires a site approval of a
value-free report before an update is submitted. The module never seals,
transports, or opens tensors; sealing, the approval authority, the clock, and
the transport are injected.

```python
# Fragment: metadata, sealed, approver, clock and transport are supplied by the site.
from datetime import timedelta

from openmed.training.federated_egress_report import (
    FederatedEgressClipping,
    FederatedEgressMechanism,
    FederatedEgressPrivacySpend,
    FederatedEgressSubmissionGuard,
    approve_federated_egress,
    render_federated_egress_report,
)

report = render_federated_egress_report(
    metadata,  # validated FederatedUpdateMetadata
    sealed_update=sealed,  # the exact bytes that would leave the site
    round_digest=round_digest,
    clipping=FederatedEgressClipping("per_example", "l2", clip_config_digest),
    mechanism=FederatedEgressMechanism("gaussian", "v1", "rdp", noise_digest),
    privacy_spend=FederatedEgressPrivacySpend(
        epsilon_spent, epsilon_budget, delta_spent, delta_budget, ledger_digest
    ),
)
approval = approve_federated_egress(
    report, approver=approver, clock=clock, valid_for=timedelta(hours=4)
)
guard = FederatedEgressSubmissionGuard(approver=approver, clock=clock)
guard.submit(
    sealed,
    report=report,
    approval=approval,
    round_digest=round_digest,
    transport=transport,
)
```

The report (`to_json()` or `to_markdown()`) is byte-stable and contains only
parameter names, shapes, dtypes and element counts, the update metadata
digests and schema fingerprint, clipping and noise-mechanism codes with
configuration digests, epsilon and delta spend bands, the privacy ledger
digest, the round digest, and the SHA-256 digest of the sealed bytes. Exact
spend and budget values stay local and are hidden from `repr`. Spend above a
budget, an update that does not declare clipping, and any report field in
`FORBIDDEN_EGRESS_REPORT_FIELDS` (site and client identifiers, paths,
endpoints, examples, text, tensors, gradients, messages, local metrics, and
patient counts, at any nesting level) fail closed. Parsing is strict: unknown
fields, duplicate keys, floats, inconsistent element counts, and unsorted
parameters are refused.

The injected approver receives the report and a domain-separated statement
binding the report digest, sealed update digest, round digest, approval time,
and expiry, and returns an opaque signature or `None` to decline. Approval
windows are whole seconds and at most seven days. Before calling `transport`, the
guard refuses a missing approval, an approval for a different report, different
sealed bytes, or another round, a signature that does not verify, and a clock
reading before approval or at or after expiry. Every refusal raises
`FederatedEgressError` with a stable `reason_code` and a fixed message; failures
in the approver, clock, or transport are reported as codes without chained
exception context.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/test_federated_egress_report.py -q
```
