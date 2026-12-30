# Federated metric disclosure

[Federated metric envelopes](federated-metrics.md) give one aggregate a safe
shape, and sealed site evaluation returns signed per-site results. Publishing cross-site metrics needs one more
control. Many overlapping questions can recover what one site, or a small
group of sites, contributed. Each answer can pass the minimum-group rule
while the difference between two answers does not.

`openmed.training.federated.metric_disclosure` is that release gate. It is
experimental private-learning tooling: it may change in a minor release until
private learning reaches general availability, targeted for OpenMed 7.0. It
performs no network request, its reports and errors carry codes, counts and
digests only, and it makes no clinical decision.

## What a query is bound to

A `MetricDisclosureQuery` names:

- the evaluated subject (a model or artifact digest)
- the metric, its kind (`rate` or `bounded_mean`) and its public clipping
  bounds
- the slice
- the set of pseudonymous site digests
- the privacy mechanism and its version
- epsilon and delta
- the minimum group size

Its `digest` does not depend on the order of the sites. The service resolves
each site's exact aggregate from a local `SiteAggregateProvider` and binds the
release to each site's population digest, such as its holdout commitment.
Exact site values and contributor counts never leave the service: they are
excluded from `repr`, and no record serializes them.

## Decisions

`FederatedMetricDisclosureService.disclose(query)` returns a
`MetricDisclosureDecision` with one of three statuses:

| Status | Meaning |
| --- | --- |
| `released` | A fresh release, recorded in the ledger. The reason is `released`, or `suppressed_small_group` when the pooled contributor count is below the minimum group and the envelope carries no value. |
| `replayed` | The same query over the same populations was already answered. The stored release and receipt are returned. There is no new noise draw and no new spend. |
| `refused` | Nothing is released. The reason code says why. |

A fresh release passes these checks, in order. The first failure is the
reason code:

| Reason code | Refused when |
| --- | --- |
| `metric_kind_unsupported` | The metric is a count. Only means and rates have a bounded per-unit effect. |
| `mechanism_not_allowed` | The policy does not allow the mechanism, or the version is not `v1`. |
| `minimum_group_below_policy` | The query lowers the policy's minimum group. |
| `site_set_too_small` | Fewer sites than the policy's `minimum_sites`. |
| `site_aggregate_missing`, `site_aggregate_mismatch` | A site has no aggregate, or one for another metric, kind or clipping interval. |
| `mixed_privacy_units` | Any site aggregate uses a privacy unit other than the policy's. |
| `drift_not_cleared` | The policy requires drift clearance and no `proceed` drift report for the subject was passed. |
| `mechanism_evidence_missing` | A Laplace or Gaussian query includes a site without clipping evidence. |
| `accountant_unavailable` | A Laplace or Gaussian query has no accountant, or the accountant lacks the budget context. |
| `query_budget_exhausted` | The ledger already holds `max_releases` fresh releases. |
| `overlapping_site_sets` | Differencing this release against earlier ones would isolate too small a group (see below). |
| `privacy_budget_exhausted` | The accountant refuses the epsilon or delta. |

A replay is checked after admission (the first six rows) and before the rest,
so an approved release stays available after a budget runs out.

## Overlapping site sets

Releases of the same subject, metric and slice can be differenced, whatever
their mechanism. Sums over the released site sets can isolate at most the
cells of the partition they generate. A cell is the set of site and
population pairs that appear in exactly the same releases. Before a fresh
release, the service adds the new site set to that partition. Every cell must
then contain at least `minimum_sites` sites and `minimum_group_size` pooled
contributors. For example, after a release over sites {A, B, C}:

- {A, B, C, D} is refused, because {D} alone becomes isolable.
- {A, B, C, D, E, F} is released, because {D, E, F} is a large enough cell.
- After both, {A, B, C, D, E} is refused, because {F} becomes isolable.

A site whose population digest changed, for example after its holdout was
re-committed, becomes a new pair. Differencing an old population against a
new one is refused the same way. Suppressed releases carry no value and do
not enter the partition.

## Budgets and the ledger

Laplace and Gaussian releases are charged to an injected accountant before
they are returned. `openmed.risk.privacy_budget.PrivacyBudgetLedger`
implements the `DisclosureAccountant` protocol directly, with `check`,
`record_release` and `render_counts_only`. Noise comes from
`openmed.risk.differential_privacy`, with sensitivity
`max_contributions_per_unit * (upper - lower) / minimum_group_size`. This bound
does not depend on the data. Released values are clamped to the clipping
interval and rounded to `release_decimals`.

Every fresh release is appended to a hash-chained ledger through the
`MetricDisclosureStore` protocol. `JsonLinesMetricDisclosureStore` writes a
local JSON Lines file and syncs each append to disk.
`InMemoryMetricDisclosureStore` is for tests. Entries hold the query, digests,
privacy parameters and the public envelope only.

On start-up the service fails closed, and refuses every request with
`failure_code`, when:

- the ledger does not verify (`ledger_unverified`), because an entry was
  edited, reordered, or carries an unknown field such as `site_id` or
  `patient_count`, or the policy's privacy unit changed;
- the ledger head differs from `expected_head_digest` (`ledger_head_mismatch`),
  because the ledger was lost, reset or rolled back;
- the accountant's release count or spent budget for the context disagrees
  with the ledger (`accountant_state_mismatch`), because the accountant
  restarted empty or the context is shared.

An additive accountant such as `PrivacyBudgetLedger` is reconciled by its
release count and summed epsilon and delta. A composing accountant, such as
the Renyi adapter in `openmed.training.federated.rdp_adapters`, reports a
composed epsilon that is not the sum of the per-release values, so it also
reports `charges_digest`: the `disclosure_charges_digest` of the `(epsilon,
delta)` pairs it was charged, in order. When that key is present the service
compares the release count and that digest instead of summed epsilon and delta.

A failed ledger write after the accountant was charged also fails closed
(`ledger_write_failed`). Record `head_digest` when you stop the service and
pass it back as `expected_head_digest`; pass `METRIC_DISCLOSURE_GENESIS_DIGEST`
for a new ledger. Dedicate the accountant context to one service.

## Receipts and privacy claims

Each approved decision carries a `MetricDisclosureReceipt`:

| Field | Private aggregate release | Metadata suppression |
| --- | --- | --- |
| `disclosure_control` | `private_aggregate_release` | `metadata_suppression` |
| `formal_privacy_claim` | `differential_privacy`, only with a `SystemRandom` noise source | always `null` |
| `epsilon`, `delta`, `accountant_context` | the accounted values | `null` |
| `test_only` | `true` for an injected noise source | `false` |

Threshold-only releases and suppressed releases are metadata suppression. So
is a Laplace or Gaussian query whose pooled group is too small: it releases no
value and spends no budget. Limitation codes state what no claim covers:

- `group_size_metadata_uses_exact_counts`: the minimum-group decision and the
  participant band use exact counts.
- `floating_point_noise`: Laplace and Gaussian noise come from floating-point
  samplers, which can leak through the low-order bits of a value (Mironov,
  CCS 2012). Rounding to `release_decimals` reduces but does not remove that
  channel, so the claim is for the real-valued mechanism.
- `slice_overlap_not_audited`: overlapping slice definitions are not
  audited against each other.
- `test_only_noise_source`: an injected noise source was used.
- `no_formal_privacy_guarantee`: the release is metadata suppression.

## Example

```python
from openmed.risk.privacy_budget import PrivacyBudgetLedger
from openmed.training.federated.metric_disclosure import (
    METRIC_DISCLOSURE_GENESIS_DIGEST,
    DisclosurePrivacyUnit,
    FederatedMetricDisclosureService,
    JsonLinesMetricDisclosureStore,
    MetricDisclosurePolicy,
    MetricDisclosureQuery,
)
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedPrivacyMechanism,
)

service = FederatedMetricDisclosureService(
    policy=MetricDisclosurePolicy(privacy_unit=DisclosurePrivacyUnit.PATIENT),
    aggregates=site_aggregates,  # a SiteAggregateProvider kept at the boundary
    store=JsonLinesMetricDisclosureStore("disclosure-ledger.jsonl"),
    accountant=PrivacyBudgetLedger(
        {"federated_metric_disclosure": {"epsilon": 2.0, "delta": 1e-6}}
    ),
    expected_head_digest=METRIC_DISCLOSURE_GENESIS_DIGEST,
)
decision = service.disclose(
    MetricDisclosureQuery(
        subject_digest=model_digest,
        metric_id="direct_identifier_recall",
        metric_kind=FederatedMetricKind.RATE,
        clipping_lower_bound=0.0,
        clipping_upper_bound=1.0,
        slice_id="all",
        site_digests=site_digests,
        privacy_mechanism=FederatedPrivacyMechanism.LAPLACE,
        epsilon=0.5,
    )
)
if decision.approved:
    publish(decision.release.to_json(), decision.receipt.to_dict())
```

The first construction of the service emits one `OpenMedExperimentalWarning`.

## Plug-in points

| Protocol | Supplied by |
| --- | --- |
| `SiteAggregateProvider` | Sealed site evaluation (#2876) or secure aggregation. Sealed results release only participant bands, so a provider built on them passes the band floor as the contributor count. |
| `DisclosureAccountant` | `PrivacyBudgetLedger` today; the Renyi accountant (#2826) through an adapter. |
| `SiteMetricAggregate.clipping_evidence_digest` | The clipping implementation (#2825). |
| `DriftClearance` | Cross-site drift reports (#2877): `candidate_digest`, `action` and `report_digest`. |
| `MetricDisclosureStore` | Any durable append-only store. |

## Limits

- The partition check covers sums and means over site sets of one subject,
  metric and slice. It does not audit overlapping slice definitions, such as
  `all` against `lang.de`. Bound slice composition with the accountant
  budget.
- Different subjects are treated as different quantities. Two releases for
  near-identical models over overlapping sites are not differenced.
- The formal claim covers the released value under the accountant's
  composition for the declared privacy unit and contribution bound. It does
  not cover the suppression decision or the participant band, and it is a
  claim about the real-valued mechanism, not its floating-point sampler.
