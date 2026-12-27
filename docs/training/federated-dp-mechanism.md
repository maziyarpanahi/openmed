# Federated differential-privacy mechanism

!!! note "Experimental"
    `openmed.training.federated.dp_mechanism` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A [round manifest](federated-round-manifests.md) declares an L2 clipping norm
`C`, a Gaussian noise multiplier `z`, and per-round epsilon and delta targets.
`FederatedDpMechanism` turns that declaration into noise actually added to the
round's aggregate. It charges a privacy accountant before anything is
released, and it records value-free evidence of what was applied. The
[aggregate metrics](federated-metrics.md) envelope covers metric releases;
this module covers model updates.

```python
from openmed.training.federated.dp_mechanism import (
    FederatedClippingAttestation,
    FederatedDpDeclaration,
    FederatedDpMechanism,
    FederatedDpRandomness,
)

declaration = FederatedDpDeclaration(
    privacy_unit="client",
    adjacency="add_remove",
    sampling="poisson",
    sampling_rate=0.1,
    placement="central",
)
mechanism = FederatedDpMechanism.from_round_manifest(
    verified_manifest,
    profile=verified_profile,
    declaration=declaration,
    participant_sampling=selection.declaration,  # secret Poisson selection
)
clipping_attestation = FederatedClippingAttestation.from_clipping_reports(
    [update.report for update in clipped_updates]   # from clip_federated_update
)
release = mechanism.apply_central(
    clipped_sum,                     # sum of the clients' clipped updates
    contributors=len(survivors),
    clipping=clipping_attestation,
    accountant=accountant,           # charged before noise is drawn
    randomness=FederatedDpRandomness(),
)
release.values     # noisy sum; divide by a public denominator to average
release.evidence   # value-free FederatedDpEvidence
```

## What the declaration states

| Field | Values | Effect |
| --- | --- | --- |
| `privacy_unit` | `client` | One client's whole update is protected. `record` is refused (`unsupported_privacy_unit`): record-level protection needs per-example clipping inside local training. |
| `adjacency` | `add_remove`, `replace_one` | Sensitivity is `C`, or `2 * C` when one client's update is replaced. Distributed noise supports `add_remove` only. |
| `sampling` | `poisson`, `full_participation` | Poisson inclusion with `sampling_rate`, or every eligible client (`sampling_rate` 1). `fixed_size` is refused (`unsupported_sampling`). |
| `placement` | `central`, `distributed` | Who adds the noise. `FederatedDpPlacement` is one enum shared with the [mechanism compatibility check](federated-mechanism-compatibility.md) (#3688), whose `none` member a declaration refuses (`invalid_declaration`). |
| `minimum_noise_contributors` | distributed only | How many honest clients' shares together carry the full noise; at most the secure-aggregation threshold. |

## Calibration

The sensitivity `D` is the adjacency factor times `C`, plus the
fixed-point codec's (#3689) `l2_rounding_inflation` when updates are
encoded. The noise standard deviation is `z * D` per
coordinate. Both are rounded up, never down.

| Case | `C` | `z` | Sensitivity | Noise std | Accountant charge |
| --- | --- | --- | --- | --- | --- |
| central, add-or-remove, Poisson `q` | 1.0 | 1.1 | 1.0 | 1.1 | `sampling_rate=q`, `clipping_norm=1.0`, `noise_multiplier=1.1` |
| central, replace one | 1.0 | 1.1 | 2.0 | 2.2 | `clipping_norm=2.0`, `noise_multiplier=1.1` |
| distributed, add-or-remove | 1.0 | 1.1 | `ceil((1.0 + inflation) * 2**f) / 2**f` | 1.1 times that, summed over shares | `sampling_rate=1`, `noise_multiplier` just below 1.1 |

Before it runs, the mechanism requires the manifest's per-round targets to
hold for the unsampled mechanism. Central noise is checked with the exact
Gaussian profile in `openmed.risk.differential_privacy.gaussian_privacy_delta`.
Distributed noise is checked with the concentrated-DP bound below and the
standard zCDP conversion. A shortfall is refused with `noise_below_target`.
Sampling amplification is credited only by the accountant, and only for
central noise backed by a secret Poisson selection declaration (see
[Participant sampling](#participant-sampling)): under distributed noise the
coordinator sees which clients took part.

## Participant sampling

Poisson amplification holds only when every eligible client joined
independently at rate `q` and nothing about the realized roster was
released. The coordinator's
[participant selection](../security/privacy-budget.md) (#3848) states
whether that is true for a round, in a `ParticipantSamplingDeclaration`.
Central noise with `sampling="poisson"` credits `q` to the accountant, so it
needs that declaration as `participant_sampling`
(`sampling_not_declared`): it must cover the manifest's round, describe
Poisson selection at the declared rate, and permit amplification at exactly
that rate (`sampling_mismatch`). A round whose status or ledger disclosed
participation, a seeded test selection, or a fixed-size, availability-driven
or operator-chosen roster is charged at `q = 1`; declare it as
`full_participation`. With `full_participation`, a supplied declaration must
not be an amplified Poisson sample. Distributed noise is always charged at
`sampling_rate=1`, so the declaration is optional there (clients cannot hold
the coordinator's object) and, when given, must describe the same selection.
The evidence records the declaration's digest as
`participant_sampling_digest`.

## Clipping evidence

`C` bounds one client's whole update. The
[update-clipping step](../private-learning/update-clipping.md) (#2825) clips
each layer to its own bound `C_l`, so an update's L2 norm is bounded by its
report's `update_norm_bound`, `sqrt(C_1**2 + ... + C_L**2)`, and `L` layers
at the policy's `global_norm_bound` reach `global_norm_bound * sqrt(L)`.
`FederatedClippingAttestation.from_clipping_reports(reports)` attests that
whole-update bound: the smallest float whose square is at least the exact
sum of squared layer bounds, over every report. All reports must come from
one policy, and the evidence digest binds the sorted report digests. The
mechanism refuses an attestation above the manifest's `C`
(`clipping_mismatch`), so choose per-layer bounds whose squares sum to at
most `C**2`, for example `C / 2` for four layers, or `C / sqrt(L)` rounded
down.

## Central noise

The coordinator adds `N(0, (z * D)**2)` to every coordinate of the clipped
sum, for example the decoded aggregate of a
[secure-aggregation](federated-secure-aggregation.md) round. The coordinator
sees the sum before noise, so the guarantee protects consumers of the release,
not the update stream (`release_only` in the compatibility check).

## Distributed noise

Each client adds discrete Gaussian noise to its encoded update before
masking. Encoded updates are integer vectors in grid units of `2**-f`, where
`f` is the codec's fractional bits. Their L2 sensitivity is bounded by the
integer `D2 = ceil(D * 2**f)`, and their L1 sensitivity by the integer
`D1 = min(floor(sqrt(d) * D2), D2**2)`, which holds for every integer vector.
Each share has parameter `s**2 = (z * D2)**2 / h` in grid units, where `h` is
`minimum_noise_contributors`. The coordinator only ever sees the masked sum,
which carries at least the full noise while `h` honest clients survive.

The privacy loss of the summed shares follows Kairouz, Liu and Steinke
(ICML 2021), arXiv:2102.06387v4, Proposition 14 eq. (17). It holds for
add-or-remove adjacency and shares with `s >= 1/2` in grid units, so
distributed noise refuses `replace_one` (`unsupported_adjacency`) and smaller
shares (`share_parameter_too_small`). With `n = h` shares, the sum gives
`epsilon**2 / 2`-concentrated DP, and the effective noise multiplier charged
to the accountant is `1 / epsilon` for

```text
epsilon = min(sqrt(D2**2 / (n s**2) + 2 tau d),
              sqrt(D2**2 / (n s**2) + 2 (D1 / (sqrt(n) s)) tau + tau**2 d),
              D2 / (sqrt(n) s) + tau sqrt(d))
tau     = 10 * sum_{k=1}^{n-1} exp(-2 pi**2 s**2 k / (k + 1))
```

Every intermediate is rounded up, so the reported epsilon is never below the
exact bound.

As in the paper (footnote 3 of Theorem 1), adding or removing a client means
zeroing its update while the `h` honest shares stay in the sum. If the
protected client may itself be one of the `h` honest noise contributors,
declare `minimum_noise_contributors` without it, so `h` shares remain on
both sides of the comparison.

```python
# On each client, with a mechanism built from the same verified records:
share = mechanism.client_noise_share(
    codec.encode_update(clipped_update),
    participant_id=pseudonym,
    clipping=one_update_attestation,
    randomness=FederatedDpRandomness(),   # exact discrete Gaussian sampler
)
masked = sa_client.mask(share.values, roster)   # send share.receipt too

# On the coordinator, after unmask_request() and before finalize():
evidence = mechanism.authorize_distributed_release(
    request, receipts=receipts, clipping=all_survivors_attestation, accountant=accountant
)
```

Distributed noise needs the round's `SecureAggregationParameters`
(`parameters_required`) and a codec (`encoding_required`) whose clipping norm,
length and parameters match (`encoding_mismatch`). The coordinator needs one
receipt from every survivor (`receipt_mismatch`).

The codec must also reserve `noise_headroom` for the summed shares
(`insufficient_noise_headroom`). The discrete Gaussian is subgaussian:
Canonne, Kamath and Steinke (NeurIPS 2020), arXiv:2004.00010v6, Lemma 16,
gives `E[exp(t X)] <= exp(t**2 s**2 / 2)` for every real `t`. The sum of `n`
independent shares is then `n s**2`-subgaussian, and the Chernoff bound with a
union bound over both signs and the `d` coordinates gives

```text
P[max_j |S_j| >= lambda] <= 2 d exp(-lambda**2 / (2 n s**2))
lambda = sqrt(2 n s**2 ln(2 d / beta))
```

The mechanism requires the smallest integer at least `lambda`, with `n` the
largest roster (`max_participants`) and
`beta = DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY` (`2**-64`), about ten
standard deviations of the summed noise for typical lengths. The noisy sum
therefore leaves the headroom, and could wrap around the ring, only with
probability at most `2**-64`; the fixed-point codec refuses to decode a sum
beyond the reserved headroom (`aggregate_out_of_range`). The share variance
depends on the codec's scale and rounding, not on its headroom, so size the
round's codec from a provisional one:

```python
from openmed.training.federated.dp_mechanism import distributed_noise_headroom
from openmed.training.federated.fixed_point import FixedPointCodec

provisional = FixedPointCodec.from_round_manifest(
    verified_manifest, parameters, fractional_bits=24
)
codec = FixedPointCodec.from_round_manifest(
    verified_manifest,
    parameters,
    fractional_bits=24,
    noise_headroom=distributed_noise_headroom(
        verified_manifest,
        profile=verified_profile,
        declaration=declaration,
        encoding=provisional,
        secure_aggregation=parameters,
    ),
)
```

`mechanism.required_noise_headroom` reports the same number for a built
mechanism; `discrete_gaussian_noise_headroom` in
`openmed.training.federated.fixed_point` computes the bound for any share
parameter, roster and length.

## Randomness

- `FederatedDpRandomness()` draws continuous noise from the operating system
  (`random.SystemRandom`) and accepts no seed. Its distributed shares come
  from the exact discrete Gaussian sampler in
  [`openmed.risk.discrete_sampling`](../privacy/dp-samplers.md) (Canonne,
  Kamath and Steinke, NeurIPS 2020, Algorithm 3) over an operating-system
  `DPRandomSource`: integer and `Fraction` arithmetic only, no floating-point
  draw. Another exact sampler, a callable `sampler(sigma_squared) -> int`, can
  be passed as `discrete_sampler`; a sampler that fails or returns a
  non-integer is refused with `invalid_noise_draw`.
- `FederatedDpRandomness.for_testing(seed)` is seeded and test-only. Its
  shares use the same exact sampler over `DPRandomSource.for_testing(seed)`.
  Evidence produced with it, or with any client's test-only share, is marked
  `eligible: false` with `test_randomness`.
- A source serves one release and then refuses reuse (`randomness_reused`).
  A mechanism authorizes one release (`mechanism_used`). Neither can be
  copied or pickled.

## Accounting

The accountant is any object with `charge(charge)` that returns `epsilon`
and `delta` and raises to refuse a round. `FederatedDpAccountingCharge`
carries exactly the parameters of the round-aware Renyi accountant's
`FederatedRenyiRound` (`round_index`, `sampling_rate`, `clipping_norm` as the
sensitivity, `noise_multiplier` as the effective multiplier), available as
`charge.renyi_round()`. The charge is made before noise is drawn
(central) or the sum is unmasked (distributed). If it fails, the release is
refused with `accounting_failed`, and the mechanism and randomness stay spent.

## What is refused before any noise

| Code | Cause |
| --- | --- |
| `noise_not_declared`, `clipping_not_declared` | The manifest has no noise multiplier or clipping norm. |
| `profile_mismatch`, `profile_disallows_mechanism` | The profile is not the manifest's or does not allow clipping and Gaussian noise. |
| `sampling_not_declared`, `sampling_mismatch` | Central Poisson noise without the coordinator's sampling declaration, or a declaration for another round, rate or procedure, or one that does not permit amplification. |
| `clipping_evidence_missing`, `clipping_mismatch` | No clipping attestation, a larger clipping norm than the manifest's, or an attestation covering other updates. |
| `insufficient_contributors`, `insufficient_noise_contributors` | Fewer contributors than the cohort quorum or the declared noise contributors. |
| `invalid_update` | A non-finite, non-real or wrongly sized aggregate, or residues outside the ring. |

## Evidence

`FederatedDpEvidence` records the mechanism, manifest, profile, declaration,
clipping, codec and participant-sampling digests, the placement, privacy unit, adjacency and
sampling, the sensitivity and noise parameters, the contributor count, the
accountant's charge and result, and eligibility. It never holds update
values, noise draws or seeds, so it is identical for two releases with
different values: a guarantee comes from the declaration and the accountant,
never from a utility score. Every rejection raises `FederatedDpError`, a
`ValueError` rooted under `OpenMedError`, with a stable `code` from
`FEDERATED_DP_ERROR_CODES` and a value-free message.

## Limits

The mechanism does not clip updates (#2825), choose a budget, or compose
rounds itself (#2826). It also does not prove that clients really added
their shares: under the honest-but-curious model it relies on their receipts.
Timing side channels of the samplers are out of scope.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_dp_mechanism.py -q
```
