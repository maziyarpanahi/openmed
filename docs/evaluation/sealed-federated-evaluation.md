# Sealed evaluation at independent sites

Public synthetic benchmarks cannot show that a model generalizes to protected
institutional data. Sealed evaluation lets an independent clinical site run a
coordinator-signed, immutable model against its own holdout and release only
a narrow, signed aggregate result. Cases, model outputs, per-case scores and
exact case counts stay at the site.

`openmed.eval.sealed_federated_client` is experimental private-learning
tooling. It performs no network request, it is deterministic for fixed
inputs, and its errors and reports carry codes, bands and digests only. It is
not a compliance certification and it makes no clinical decision.

## Roles

- The **coordinator** builds a `SealedEvaluationRequest`: a request nonce, the
  model digest and a signature over `sealed_model_signing_payload(model_digest)`,
  the site's published holdout-commitment digest, the charter digest, the
  scorer digest, the requested metrics, the minimum-cell size, the interval
  confidence, the release precision and, optionally, the expected
  environment-lock digest.
- The **evaluator site** runs `SealedFederatedClient.evaluate(request)` with
  its own model loader, holdout, scorer, charter terms, keys and environment
  lock, and returns the `SealedEvaluationResult`.
- The coordinator checks the result offline with
  `verify_sealed_evaluation_result`.

## What the site checks before running

The client refuses with a `SealedEvaluationError` whose `code` is a
`SealedEvaluationRefusal`, in this order:

| Code | Meaning |
| --- | --- |
| `charter_mismatch` | The request names a charter the site did not sign. |
| `metric_not_chartered` | A requested metric is outside the charter. |
| `minimum_group_below_charter` | The request lowers the charter's minimum cell. |
| `model_signature_invalid` | The model signature does not verify. |
| `model_digest_mismatch` | The loaded artifact is not the signed model. |
| `holdout_commitment_mismatch` | The holdout is not the committed holdout. |
| `scorer_mismatch` | The scoring harness differs from the agreed one. |
| `environment_mismatch` | The environment lock differs from the expected one. |
| `request_replayed` / `query_budget_exhausted` | The ledger refuses the request. |

Only then does the ledger admit the request. An admitted request stays spent
even if execution fails, so failures cannot be used to probe the holdout.
`InMemorySealedRequestLedger(max_requests=...)` bounds how many different
requests a holdout answers; sites that need persistence implement the
`SealedRequestLedger` protocol.

## What runs at the site

Each case goes to `model.predict`, then `scorer.score`, which returns one
value inside the metric's public bounds, or `None` when the metric does not
apply to that case. An optional `SealedLocalRetention` receives raw outputs
for site-controlled storage. Nothing from this loop is serialized by the
client.

The loop runs under an in-process socket guard. Any connection, DNS lookup or
datagram send attempt makes the run fail with `network_egress_attempted`,
even when the model catches the error. This is defense in depth; run sealed
evaluation in an OS-level network-isolated environment as well.

Exceptions from the holdout, model, scorer or retention sink become
`holdout_read_failed`, `model_execution_failed`, `scorer_failed` or
`local_retention_failed`, with the original exception suppressed so its text
cannot leave the site. Out-of-bounds, non-finite, boolean or unexpected
observations become `invalid_observation`.

## What leaves the site

The result carries one `FederatedMetricEnvelope` per requested metric (the
envelope from `openmed.training.federated_metrics`) plus the request, model,
holdout-commitment, charter, scorer, environment-lock and evaluator digests,
a coarse `case_count_band`, a `result_digest` and the evaluator signature.

Disclosure controls applied to each metric:

- **Minimum cell.** A metric with fewer contributing cases than
  `minimum_group_size` is suppressed: no value and no interval.
- **Coarse counts.** Only the participant band relative to the minimum cell
  is released, never the exact count.
- **Count-free uncertainty.** The interval half-width uses the largest
  variance a bounded value can have and the lower edge of the disclosed band,
  so interval width reveals nothing beyond the band. Intervals are therefore
  conservative.
- **Rounding.** Values round to `release_decimals` (2, 3 or 4); interval
  bounds round outward.
- **Optional noise.** `DeterministicLaplaceNoise(seed=..., epsilon=...)` adds
  Laplace noise derived from a site-held seed and the request digest, with
  sensitivity `(upper - lower) / band_floor`, and widens the interval by the
  noise quantile. Repeating a request returns the same noise; the ledger
  bounds differencing across requests. Budget accounting belongs to the
  federation's privacy accountant.

Count metrics are not released. A metric is the mean of per-case values, so
one case changes it by a bounded amount.

## Verify a received result

```python
from openmed.eval.sealed_federated_client import verify_sealed_evaluation_result

verification = verify_sealed_evaluation_result(
    received_payload,
    verifier=site_verifier,
    request=request,
    trusted_evaluator_digests={evaluator_digest},
)
assert verification.valid, verification.reason_codes
```

Reason codes are `valid`, `invalid_result`, `result_digest_mismatch`,
`signature_invalid`, `request_mismatch`, `metric_set_mismatch` and
`untrusted_evaluator`. `SealedEvaluationResult.from_dict` and
`SealedEvaluationRequest.from_dict` accept closed field sets only, so a payload
carrying fields such as `site_id`, `patient_count` or `examples` is rejected
with a fixed message.

To compare a candidate's signed results with each site's signed baseline
without exposing slice values, see
[private cross-site drift](cross-site-drift.md).

## Plug-in points

The module defines small protocols so the federation's real components can
plug in without changing this code:

| Protocol | Supplied by |
| --- | --- |
| `SealedEvaluationCharter` | Signed evaluation charters. `SealedCharterTerms` is a plain implementation. |
| `SealedHoldout` | A committed patient-level site split: `SiteHoldoutSplit.sealed_holdout(examples, patient_key_of=...)` ([site holdouts](holdout-commitments.md#federated-patient-level-site-holdouts)). |
| `SealedSigner`, `SealedSignatureVerifier` | Signed evidence and site key custody. `HmacSealedKey` covers shared-key, air-gapped exchanges and tests. |
| `SealedEnvironmentLock` | Signed environment locks. |
| `evaluator_digest` | The pseudonymous site identity. Never pass a site name. |
| `SealedReleaseNoise` | A federation privacy mechanism. |

## Limits

- The socket guard covers Python-level sockets in the evaluator process, not
  native extensions or child processes.
- Interval coverage assumes independent cases; it is conservative for that
  model, not for arbitrary clustering.
- The HMAC helper uses a shared key. Use asymmetric site keys when the
  coordinator must not be able to forge results.
- This module is the tooling for sealed evaluation, not evidence of it.
  Shipping it does not meet the private-learning GA criterion for sealed
  evaluation at independent clinical sites: that needs signed results from
  real independent sites, recorded as GA evidence in the release readiness
  gate.
