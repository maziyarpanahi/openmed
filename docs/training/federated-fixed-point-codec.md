# Federated fixed-point codec

!!! note "Experimental"
    `openmed.training.federated.fixed_point` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

[Secure aggregation](federated-secure-aggregation.md) sums integers modulo
`2**k`. Adapter deltas are floats. `FixedPointCodec` converts between the two
under a versioned declaration, and refuses any configuration whose sum it
cannot prove stays inside the ring.

```python
from openmed.training.federated.fixed_point import FixedPointCodec
from openmed.training.federated.secure_shares import SecureAggregationParameters

parameters = SecureAggregationParameters.from_round_manifest(manifest, modulus_bits=64)
codec = FixedPointCodec.from_round_manifest(manifest, parameters, fractional_bits=24)

residues = codec.encode_update(adapter_delta)   # on each client
update = client.mask(residues, roster)

decoded = codec.decode_aggregate(coordinator.finalize())   # after unmasking
decoded.values        # sum of the clients' deltas, flat, in layout order
decoded.error_bound   # bound on the per-coordinate decoding error
codec.split(decoded.values)   # row-major values per adapter parameter
```

## What the codec declares

| Field | Meaning |
| --- | --- |
| `parameters_digest`, `modulus_bits`, `max_participants` | The secure-aggregation parameters the codec belongs to. `max_participants` is the largest number of summed contributions. |
| `layout` | The adapter parameters (released `FederatedParameterMetadata`), in name order. Their row-major elements, concatenated, form the encoded vector. |
| `fractional_bits` | The scale `2**fractional_bits`. A power of two, so multiplying a float by it is exact and only rounding adds error. |
| `coordinate_bound` | The largest absolute value a coordinate may have. It defaults to the round's L2 clipping norm, which bounds every coordinate of a clipped update. |
| `clipping_norm` | The round's L2 clipping norm, or `null` when the round does not clip. |
| `rounding` | `nearest_even` (default) or `stochastic`. |
| `range_policy` | `reject` (default) or `saturate` for values beyond the coordinate bound. |
| `noise_headroom` | Magnitude reserved for integer noise added in the ring; `0` without such noise. |
| `signed_encoding` | Always `twos_complement`. |

The codec's `digest` covers every field. Records that reference a codec by
digest stop matching when any numeric choice changes.

## The no-overflow proof

Let `M = ceil(coordinate_bound * 2**fractional_bits)`, the largest magnitude
one encoded coordinate can have under either rounding rule. The codec is
constructed only when

```text
max_participants * M + noise_headroom < 2**(k - 1)
```

and fails with `aggregate_bound_unprovable` otherwise. The sum of up to
`max_participants` encodings then lies strictly between `-2**(k - 1)` and
`2**(k - 1)`, so it never wraps around the ring, and its two's complement
interpretation is exact. For example, with `k = 16`, scale `2**8` and bound
`1.0`, `M` is 256: 127 participants are accepted (`127 * 256 = 32512`) and 128
are refused (`128 * 256 = 2**15`).

Decoding also needs the number of contributions. `decode()` and
`decode_aggregate()` reject a residue whose signed value exceeds
`contributors * M + noise_headroom` (`aggregate_out_of_range`): no set of valid
encodings can produce it, so a wrapped or forged sum is never decoded as an
update.

Integer noise added in the ring is unbounded, so the headroom holds it only
with high probability. `discrete_gaussian_noise_headroom(sigma_squared,
shares=n, dimension=d, failure_probability=beta)` returns the smallest
integer at least `sqrt(2 n sigma**2 ln(2 d / beta))`: by the subgaussian
moment bound of the discrete Gaussian (Canonne, Kamath and Steinke,
arXiv:2004.00010v6, Lemma 16) and a union bound over both signs and `d`
coordinates, the sum of `n` shares `N_Z(0, sigma**2)` exceeds it in some
coordinate with probability at most `beta`. The
[DP mechanism](federated-dp-mechanism.md) sizes and checks the headroom of
distributed noise this way.

## Rounding and error bounds

| Rounding | Per-coordinate error | Notes |
| --- | --- | --- |
| `nearest_even` | at most `2**-(fractional_bits + 1)` | Deterministic. Ties round to the even integer: `0.5` and `-0.5` quanta to `0`, `1.5` and `2.5` quanta to `2`. |
| `stochastic` | below `2**-fractional_bits` | Unbiased. Pass a source with `randbelow()`, for example `openmed.risk.discrete_sampling.DPRandomSource()`: the fractional part is a dyadic rational `p / 2**j`, and the value rounds up when `randbelow(2**j) < p`, with probability exactly `p / 2**j`. A source with only `random()`, for example `random.SystemRandom()`, compares a 53-bit float draw with the exact fractional part, so the probability is off by less than `2**-53`. Seeded sources (`DPRandomSource.for_testing(seed)`, `random.Random`) are for tests only. |

`aggregate_error_bound(n)` bounds the decoded sum of `n` contributions against
the exact sum of their inputs: `n` times the per-coordinate error, plus the
float conversion error once the sum exceeds `2**53`. `l2_rounding_inflation`
is `sqrt(vector_length)` times the per-coordinate error: rounding can grow an
update's L2 norm by at most that much, so `l2_sensitivity_bound`, the clipping
norm plus the inflation, is the sensitivity a differential-privacy mechanism
applied to encoded updates must use. Saturation clamps coordinates, which
never increases the L2 norm.

## What is rejected

| Code | Cause |
| --- | --- |
| `aggregate_bound_unprovable` | The configuration could wrap around the ring. |
| `clipping_undeclared` | An unclipped round without an explicit coordinate bound. |
| `coordinate_bound_below_clipping` | With `reject`, a coordinate bound below the clipping norm would refuse valid clipped updates. |
| `parameters_mismatch` | The codec, parameters, manifest or aggregate belong to different rounds. |
| `length_mismatch`, `shape_mismatch`, `missing_parameter`, `unexpected_parameter` | The update does not match the layout. |
| `invalid_value`, `non_finite_value`, `value_out_of_range` | A value is not a real number, is NaN or infinite, or exceeds the bound under `reject`. Non-finite values are rejected even under `saturate`. |
| `rng_required`, `rng_not_allowed`, `invalid_rng` | A random source is missing for stochastic rounding, passed for deterministic rounding, has neither `randbelow()` nor `random()`, or returned a draw outside its range. |
| `invalid_residues`, `contributor_count_out_of_range`, `aggregate_out_of_range` | A residue vector, contributor count or decoded magnitude is impossible. |

Every rejection raises `FixedPointCodecError`, a `ValueError` rooted under
`OpenMedError`, with a stable `code` from `FIXED_POINT_ERROR_CODES`. Messages
never contain values, shapes or parameter names.

## Limits

The codec owns the numeric domain only. It does not clip updates, add noise,
choose a privacy budget or authenticate anything. Choose `fractional_bits`
for the precision you need and `k` large enough for the proof: each extra
fractional bit halves the error and doubles `M`.

Run the offline checks, including the property tests, with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_fixed_point.py -q
```
