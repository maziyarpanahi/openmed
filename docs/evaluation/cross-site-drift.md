# Private cross-site drift

A model trained across sites can pass aggregate gates while one site's
language slice, specialty slice or critical-identifier performance gets worse.
`openmed.eval.cross_site_drift` compares each site's signed sealed-evaluation
result for a candidate model with the same site's signed baseline result,
metric by metric, and turns the comparison into one of four actions:
`proceed`, `review`, `hold` or `rollback`.

The comparison uses only what a site already released through
[sealed evaluation](sealed-federated-evaluation.md): rounded values,
conservative intervals that already include any privacy-noise margin,
participant bands and suppression. Reports carry status codes, metric
identifiers, pseudonymous evaluator digests and digests. They never carry a
value, delta, interval or count from any site. The module is deterministic,
performs no network request and is experimental private-learning tooling. It
is not a compliance certification and it does not make clinical decisions.

## Policy

```python
from openmed.eval.cross_site_drift import (
    CrossSiteDriftPolicy,
    DriftDirection,
    DriftMetricRule,
    detect_cross_site_drift,
)

policy = CrossSiteDriftPolicy(
    rules=(
        DriftMetricRule("direct_identifier_recall", tolerance=0.01, critical=True),
        DriftMetricRule("direct_identifier_recall.lang-de", tolerance=0.01, critical=True),
        DriftMetricRule(
            "critical_leakage_rate",
            direction=DriftDirection.LOWER_IS_BETTER,
            critical=True,
        ),
        DriftMetricRule("clinical_utility_f1", tolerance=0.02),
    ),
    minimum_reporting_sites=2,
)
report = detect_cross_site_drift(
    candidate_results,
    baseline_results,
    policy=policy,
    verifier=site_key_verifier,
)
```

Each site contributes at most one current result and one baseline result,
paired by evaluator digest. All current results must name the same candidate
model digest.

## Per-metric status

| Status | When |
| --- | --- |
| `stable` | The released change in the bad direction is within `tolerance`. |
| `possible_degradation` | The change exceeds `tolerance` but the intervals overlap, or there is no interval. |
| `confirmed_degradation` | The change exceeds `tolerance` and the intervals are separated. |
| `suppressed` | Either release is below the minimum cell. Suppressed slices are never compared. |
| `metric_missing` | A result did not release the metric. |
| `baseline_missing` | The site has no baseline. |
| `current_missing` | A site with a baseline did not report for the candidate. |
| `incomparable` | Holdout commitment, scorer, metric kind, clipping bounds, minimum cell or interval confidence differ, or the environment lock changed under `require_same_environment=True`. |
| `no_uncertainty` | A noisy release (Laplace or Gaussian) carries no interval. |
| `unverified` | The result digest, signature or trusted-evaluator check failed. |

## Actions

| Status | Critical metric | Other metric |
| --- | --- | --- |
| `stable` | proceed | proceed |
| `possible_degradation` | hold | review |
| `confirmed_degradation` | rollback | hold |
| `current_missing` | hold | review |
| `unverified` | hold | hold |
| any other status | review | review |

The report action is the most severe action across findings. Fewer verified
current sites than `minimum_reporting_sites` adds `insufficient_sites` and
raises the action to at least `hold`. A changed environment-lock digest adds
`environment_changed` unless the policy makes it incomparable.

Drift detection never promotes or rolls back a model by itself. It reports the
action for the [promotion gate](private-model-promotion.md) and for human
reviewers.

## Who sees what

- `report.to_dict()` is the governance view. It holds one finding per site and
  metric (evaluator digest, metric identifier, status, critical flag, action),
  plus the candidate, policy, result and report digests.
- `report.participant_summary()` is the view shared with every participant.
  It holds the action, reason codes, the metric identifiers that drove the
  action and the number of reporting sites. No finding is attributed to a
  site.
- `report.site_view(evaluator_digest)` returns one site's own findings for
  delivery to that site.

`verify_cross_site_drift_report(report)` recomputes `report_digest`, so a
report whose action or findings were edited after creation is detected.

## Limits

- Separated intervals are conservative evidence of degradation; overlapping
  intervals do not prove stability, which is why a critical possible
  degradation holds the candidate.
- Small slices are suppressed by design. Recover coverage by pooling slices
  in the charter, not by lowering the minimum cell.
