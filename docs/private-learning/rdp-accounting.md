# Renyi privacy accounting for federated rounds

!!! warning "Experimental"
    `openmed.training.federated.rdp_accountant` is part of the experimental
    private-learning API (GA target 7.0). It may change in a minor release;
    see the experimental level in the
    [API deprecation policy](../compliance/api-deprecation-policy.md#experimental-apis).
    Import it from its submodule; the package re-exports nothing.

OpenMed accounts for the privacy cost of a federated training round before the
round is admitted to a federation schedule. The accountant is offline and
deterministic: it consumes sampling, clipping, and noise mechanics only, keeps
no participant identifiers, and needs no third-party package: it imports the
Python standard library and OpenMed's error root (`openmed.core.errors`), so
`RdpAccountantError` also satisfies `except OpenMedError`.

## Round bound

For a round that retains participants with probability `q` and adds Gaussian
noise with multiplier `z`, the Renyi divergence of order `alpha > 1` between
neighbouring round outputs is bounded by convexity of the Renyi divergence in
the retained/absent mixture:

```text
eps_round(alpha) = log(1 - q + q * exp((alpha - 1) * alpha / (2 * z ** 2)))
                   / (alpha - 1)
```

Three properties make this bound usable in a privacy gate:

- It holds for any real `alpha > 1`, not only for integer orders.
- At `q == 1` it is exact and reduces to `alpha / (2 * z ** 2)`, the Gaussian
  mechanism's RDP.
- The clipping norm cancels out: the additive noise standard deviation is
  `noise_multiplier * clipping_norm`, so the bound depends on the multiplier
  and the sampling rate, not on the clip size.

## Composition and conversion

Renyi divergences are additive, so a schedule's cost is the per-order sum of
its rounds:

```text
eps_total(alpha) = sum(eps_round(alpha) for each round)
```

The composed curve converts to a single `(epsilon, delta)` guarantee by taking
the best order, and an empty schedule reports `epsilon = 0` without applying a
conversion to a vacuous curve:

```text
epsilon = min over alpha of (eps_total(alpha) + log(1 / delta) / (alpha - 1))
```

## Usage

```python
from openmed.training.federated.rdp_accountant import (
    FederatedRenyiRound,
    RenyiFederationPolicy,
    account_federated_rounds,
    evaluate_federation_round,
)

schedule = [
    FederatedRenyiRound(
        round_index=0,
        sampling_rate=0.25,
        clipping_norm=1.0,
        noise_multiplier=1.0,
    )
]

report = account_federated_rounds(schedule, orders=(2, 4), delta=1e-5)
print(report.to_json())

policy = RenyiFederationPolicy(max_epsilon=8.0, max_delta=1e-5)
decision = evaluate_federation_round(policy, schedule, candidate_round)
print(decision.allowed, decision.reason_code)
```

`account_federated_rounds` returns a `RenyiAccountingReport` whose `to_dict()`
follows a fixed field order (`round_count`, `orders`, `epsilons`, `delta`,
`epsilon`) and whose `to_json()` is canonical, so byte-identical inputs always
produce byte-identical reports.

## Admitting a round

`evaluate_federation_round` charges a candidate round on top of the accepted
schedule and returns a `RenyiRoundDecision`. The checks run in a fixed order so
that the reported reason is stable:

| Reason code | Raised when |
| --- | --- |
| `round_limit_exceeded` | The schedule plus the candidate exceeds `max_rounds`. |
| `delta_exceeded` | The requested target delta exceeds the policy's `max_delta`. |
| `epsilon_exceeded` | The projected epsilon exceeds `max_epsilon`. |
| `within_policy` | The candidate may be admitted. |

A blocked round still returns a full report, computed against the policy delta,
so operators can see how far the federation is from its ceiling before the
round runs. The accountant decides admission only; it never runs training,
contacts a coordinator, or mutates the schedule.

## Determinism and privacy boundary

- Rounds are validated and then ordered by `(round_index, sampling_rate,
  clipping_norm, noise_multiplier)`, and duplicate round indices are rejected,
  so floating-point sums do not depend on caller iteration order.
- Reports describe mechanics and counts only: round count, order grid, epsilon
  curve, delta, epsilon. They contain no participant, site, patient, record, or
  update payload.
- `fingerprint_accounting_report` returns a domain-separated
  `sha256:<hex>` digest over the canonical report payload, suitable for audit
  records that must not embed raw accounting inputs.
- Validation errors name the rejected field but never echo the rejected value.

## Limits

| Constant | Value | Purpose |
| --- | --- | --- |
| `DEFAULT_RENYI_ORDERS` | `(2, 4, 8, 16, 32, 64)` | Default order grid. |
| `MAX_RENYI_ORDER` | `4096` | Largest admissible order. |
| `MAX_RENYI_ORDERS` | `64` | Largest admissible order grid. |
| `MAX_ACCOUNTED_ROUNDS` | `1000000` | Largest admissible schedule or round limit. |
| `MAX_CLIPPING_NORM` | `1e12` | Largest admissible clipping norm. |
| `MIN_NOISE_MULTIPLIER` | `1e-6` | Smallest admissible noise multiplier; keeps every per-round and composed value finite. |
| `MAX_NOISE_MULTIPLIER` | `1e6` | Largest admissible noise multiplier. |

## Adapters for other private-learning components

`openmed.training.federated.rdp_adapters` plugs this accountant into three
components that take an accountant through their own protocols:

| Adapter | Protocol | What it composes |
| --- | --- | --- |
| `RenyiSiteAccountant` | `SiteRoundAccountant` of the [site budget allocator](site-budget-allocation.md) | The site's completed rounds plus the projected ones, from a `round_parameters` mapping of `FederatedRenyiRound` per round index. Call `record_round(index)` when the allocator commits or expires the site's reservation. |
| `RenyiDisclosureAccountant` | `DisclosureAccountant` of the [metric disclosure service](../training/federated-metric-disclosure.md) | Each Gaussian release as one unsampled Gaussian mechanism with multiplier `gaussian_scale(1, epsilon, delta)`, which is independent of the release's sensitivity. Laplace releases (`delta == 0`) are refused. It reports `charges_digest`, so the service reconciles it by its charges rather than by summed epsilon. |
| `RenyiCheckpointAccountant` | `AccountantStatePort` of [durable accountant checkpoints](../training/federated-accountant-checkpoints.md) | Reserved `subsampled_gaussian` rounds with exactly `sampling_rate`, `clipping_norm` and `noise_multiplier`, under the `rdp` composition. |

A site accountant prices a projected round from its own round parameters, so a
completed round projected again is refused (`accounting_failed`) rather than
priced at zero. The disclosure adapter accounts each release's multiplier
reduced by a relative `1e-9`, so floating-point rounding of the drawn noise
scale can only overstate the loss; the floating-point sampling limitation of
the disclosure receipts still applies. Errors are `RenyiAdapterError` with a
closed `code`.

## Property tests

`tests/unit/training/federated/test_rdp_accountant_properties.py` checks the
composition invariants with Hypothesis (marked `contract`, so they run on pull
requests). Strategies draw sampling rates in `[1e-4, 1]`, noise multipliers in
`[0.5, 20]`, clipping norms in `[0.01, 100]`, up to 24 rounds, order grids from
2 to 256 and delta targets in `[1e-12, 0.5]`. Each property runs under a fixed
profile with no deadline and no example database, once per pinned regression
seed:

- adding a round never lowers epsilon or any point of the composed curve;
- composing the same rounds in any order gives the same report, and identical
  rounds compose to a multiple of one round's curve;
- a smaller delta never yields a smaller epsilon;
- a sampling rate of 1 matches the unsampled Gaussian bound, and sampling never
  exceeds it;
- finite inputs never yield NaN or infinity;
- a projected round over the federation budget, checked against an independent
  reference bound, is always refused.

A negative control runs the same properties against an accountant that drops
the last round and requires them to catch it.

A further property covers the whole domain `FederatedRenyiRound` accepts:
noise multipliers from `MIN_NOISE_MULTIPLIER` up, any order up to
`MAX_RENYI_ORDER` and sampling rates down to the smallest positive float. Each
round value must be finite and lie between zero and the unsampled Gaussian
bound, so neither overflow, `log(0)` at tiny sampling rates nor cancellation
below about `1e-15` can slip through; pinned examples cover the noise floor at
orders 2 and 4096 and sampling rates of `1e-17` (order 64) and `4.3e-17`
(order 3).

## See also

- [Federated round lifecycle](../training/federated-round-lifecycle.md)
- [Federated aggregate metrics](../training/federated-metrics.md)
- [Federated update metadata](../training/federated-update-metadata.md)
- [Privacy budget](../security/privacy-budget.md)
