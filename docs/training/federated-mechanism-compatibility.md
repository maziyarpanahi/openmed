# Federated mechanism compatibility

!!! note "Experimental"
    `openmed.training.federated.mechanism_compatibility` is part of
    experimental private learning. It may change in a minor release until
    general availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

[Secure aggregation](federated-secure-aggregation.md) hides every individual
update and shows the coordinator only their sum. Coordinate trimming, the
norm-clipped mean, per-client contribution scoring and coordinator-side
clipping all need individual updates, so they cannot run on top of it. Noise that
clients add in shares protects only once the shares are summed under a mask.
This module turns those facts into an executable check that runs before a
round starts. Independent features therefore cannot be combined under
contradictory privacy claims.

```python
from openmed.training.federated.mechanism_compatibility import (
    FederatedAggregationConfiguration,
    require_mechanism_compatibility,
)

configuration = FederatedAggregationConfiguration(
    secure_aggregation="pairwise_masked_sum_v1",
    aggregation_rule="mean",
    clipping="client",
    noise="distributed",
    secure_aggregation_threshold=10,
    fixed_point_codec_digest=codec.digest,
)
decision = require_mechanism_compatibility(
    configuration, manifest=verified_manifest, profile=verified_profile
)
decision.reviewed_combination  # "masked-sum"
decision.noise_trust_boundary  # coordinator_and_release
```

## The configuration

| Field | Values |
| --- | --- |
| `secure_aggregation` | `none` (plaintext updates) or `pairwise_masked_sum_v1`. |
| `aggregation_rule` | `sum`, `mean`, `coordinate_trimmed_mean` or `norm_clipped_mean`. |
| `contribution_scoring` | `none`, `per_client` or `aggregate_only`. |
| `clipping` | `none`, `client` or `coordinator`. |
| `noise` | `none`, `central` (the coordinator adds Gaussian noise to the aggregate) or `distributed` (each client adds a share before masking). |
| `secure_aggregation_threshold` | The masked protocol's survivor threshold; `null` for plaintext. |
| `fixed_point_codec_digest` | The round's [fixed-point codec](federated-fixed-point-codec.md) under masking; `null` for plaintext. |

The configuration is frozen, versioned and has a `sha256:` digest.
`from_json()` rejects duplicate keys, fractional numbers and unknown tokens.

Only implemented rules have a token: the sum and mean, and the two
[robust strategies](../private-learning/robust-aggregation.md). A rule such
as the coordinate median or Krum is refused as an unknown token
(`invalid_configuration`) until it has an implementation, and its token then
comes with a new matrix version.

## The matrix

`DEFAULT_FEDERATED_MECHANISM_MATRIX` is the v1 matrix. It has three kinds of
rows, and its `digest` is recorded in every decision.

What each protocol shows the coordinator:

| Protocol | Observations | Masks updates | Needs a codec | Trust assumptions |
| --- | --- | --- | --- | --- |
| `none` | `individual_updates`, `aggregate_sum`, `contributor_count` | no | no | none |
| `pairwise_masked_sum_v1` | `aggregate_sum`, `contributor_count` | yes | yes | honest-but-curious coordinator, collusion below the group threshold, authenticated transport |

What each mechanism needs:

| Mechanism | Needs | Profile mechanism |
| --- | --- | --- |
| `sum` | `aggregate_sum` | |
| `mean` | `aggregate_sum`, `contributor_count` | |
| `coordinate_trimmed_mean`, `norm_clipped_mean` | `individual_updates` | |
| `per_client` scoring | `individual_updates` | |
| `aggregate_only` scoring | `aggregate_sum` | |
| `client` clipping | nothing at the coordinator | `l2_update_clipping` |
| `coordinator` clipping | `individual_updates` | `l2_update_clipping` |
| `central` noise | `aggregate_sum`; protects the release only | `gaussian_dp_noise` |
| `distributed` noise | a masking protocol; protects against the coordinator as well | `gaussian_dp_noise` |

The reviewed combination families:

| Family | Protocol | Rules | Scoring | Clipping | Noise |
| --- | --- | --- | --- | --- | --- |
| `plaintext-sum` | `none` | sum, mean | any | any | none, central |
| `plaintext-robust` | `none` | the robust rules | none, per-client | any | none |
| `masked-sum` | `pairwise_masked_sum_v1` | sum, mean | none, aggregate-only | none, client | any |

A protocol row may also list `secure_operations`: mechanisms the protocol
computes over hidden updates, such as a secure median. These need no
individual observations. The v1 rows list none, so a per-client strategy
under masking is rejected until a separately reviewed protocol and matrix
version supply that operation.

## The check

`check_mechanism_compatibility()` returns a `FederatedMechanismDecision`, and
`require_mechanism_compatibility()` raises `FederatedMechanismCompatibilityError`
(`incompatible_mechanisms`, with the `reason_codes`) instead of returning a
failed decision. Both are deterministic, read no clock or network, and never
change the configuration. The check:

| Reason code | Rule |
| --- | --- |
| `individual_updates_unavailable`, `aggregate_sum_unavailable`, `contributor_count_unavailable` | A mechanism needs an observation the protocol does not provide. |
| `masking_required` | Distributed noise without a masking protocol. |
| `noise_requires_sum_aggregation`, `noise_requires_clipping` | Gaussian noise is calibrated for a clipped sum, so it needs `sum` or `mean` and clipping. |
| `noise_not_declared`, `declared_noise_unplaced` | Noise is placed without a noise multiplier in the manifest, or the manifest declares noise that no placement adds. |
| `clipping_not_declared`, `declared_clipping_unplaced` | The same rule for the clipping norm. |
| `profile_mismatch`, `profile_disallows_mechanism`, `trust_assumption_missing` | The profile is not the manifest's, does not allow a mechanism used, or lacks an assumption the protocol needs. |
| `threshold_required`, `quorum_weakened`, `threshold_exceeds_cohort`, `threshold_without_masking` | A masking protocol needs a threshold of at least the cohort quorum and minimum group size, and at most the cohort maximum. Plaintext takes none. |
| `fixed_point_codec_required`, `codec_without_masking` | A masking protocol needs a codec digest; plaintext takes none. |
| `parameters_mismatch` | Supplied secure-aggregation parameters belong to another round or threshold. |
| `combination_not_reviewed` | Every rule holds, but no reviewed family admits the combination. |

Each finding names a controlled subject, such as
`aggregation_rule:coordinate_trimmed_mean` or `gaussian_dp_noise`, never a
value. A decision carries the configuration, matrix, manifest and profile
digests, so it applies to exactly those versions. It contains no suggested alternative: an incompatible masked
configuration is rejected, not downgraded to plaintext, and a weak threshold
is rejected, not raised.

## Limits

The check governs information access between declared mechanisms. It does
not implement secure computation, prove the protocol secure, or replace the
private-learning version compatibility matrix (#3215). The v1
[protocol profile](federated-protocol-profile.md) does not yet list secure aggregation or robust
aggregation as mechanisms, so the matrix keys those by its own tokens and
uses profile mechanisms only for clipping and noise.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_mechanism_compatibility.py -q
```
