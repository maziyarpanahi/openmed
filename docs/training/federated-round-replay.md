# Federated round replay

!!! note "Experimental"
    `openmed.training.federated.round_replay` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

Private client updates cannot be kept or shared with developers, so a change
to the coordinator cannot be checked against real rounds. Round replay checks
it against synthetic rounds instead. A recorded transcript captures everything
the coordinator decided in one synthetic round: who enrolled, who made each
roster, whose update was accepted, recovered or aggregated, how the round
ended, and the digests of every roster, request, aggregate and
[aggregate commitment](federated-aggregate-commitments.md). Replaying the
transcript with the same manifest and seed runs the round again on the current
code and names every field that changed.

```python
from openmed.training.federated.round_replay import (
    FederatedReplayFailure,
    FederatedReplayScenario,
    FederatedRoundTranscript,
    record_round_transcript,
    replay_round,
)

# manifest was verified with verify_round_manifest() against its trusted digest.
scenario = FederatedReplayScenario(
    participant_count=9,
    dropout_recovery=True,
    failures=(
        (1, FederatedReplayFailure.BEFORE_SHARING),
        (3, FederatedReplayFailure.BEFORE_SUBMISSION),
        (5, FederatedReplayFailure.BEFORE_UNMASKING),
    ),
)
transcript = record_round_transcript(manifest, scenario, seed=replay_seed)
recorded_json = transcript.to_json()  # keep it with the 32-byte seed

# Later, after a coordinator change:
comparison = replay_round(
    manifest, FederatedRoundTranscript.from_json(recorded_json), seed=replay_seed
)
assert comparison.matches, comparison.mismatched_fields
```

## Synthetic clients

`FederatedReplayScenario` describes the cohort, never real sites:

| Field | Meaning |
| --- | --- |
| `participant_count` | Synthetic clients, 2 to 1,024 and at most the manifest's maximum participants. Client `i` is `synthetic-` followed by `i` as four digits. |
| `modulus_bits` | Secure-aggregation ring size, a multiple of 8 from 16 to 128 (default 32). |
| `update_bound` | Largest absolute synthetic update element (default 1,000). The cohort sum must fit the signed ring. |
| `dropout_recovery` | Run [dropout recovery](federated-dropout-recovery.md) instead of plain [secure aggregation](federated-secure-aggregation.md). |
| `threshold` | Optional quorum above the manifest's cohort minimum. |
| `failures` | `(index, failure)` pairs, sorted by unique index. |

Failures cover each way a client can deviate:

| Failure | What the client does |
| --- | --- |
| `before_enrollment` | Never advertises its keys. |
| `before_sharing` | Enrolls but never sends its Shamir shares (dropout recovery only). |
| `before_submission` | Is on the masking roster but never submits a masked update. |
| `before_unmasking` | Submits, then never answers the unmask request. |
| `duplicate_submission` | Submits the same masked update twice; the second copy must be rejected. |

Every client seed (masking, self-mask, share key and Shamir coefficients) and
every synthetic update is derived with domain-separated SHA-256 and SHAKE-256
from the replay seed, the manifest digest and the client pseudonym. The same
manifest and seed therefore always produce the same round, and a different
seed produces different masks, aggregate and commitment with the same
decisions. Replay uses the clients' seed parameters for reproducibility; a
real deployment never passes them.

The replay drives the real `SecureAggregationCoordinator` or
`DropoutRecoveryCoordinator`. Every message crosses its canonical wire
encoding, as over a transport. The secure-aggregation modules need the
`cryptography` package from the `openmed[federated]` extra; without it,
recording raises `cryptography_unavailable`.

## Transcript

`FederatedRoundTranscript.to_json()` is byte-stable, and `digest` is its
domain-separated `sha256:` reference. The transcript holds no seed, no update
value, no mask and no pseudonym:

| Field | Meaning |
| --- | --- |
| `manifest_digest` | The round manifest the round ran under. |
| `seed_digest` | `replay_seed_digest(manifest_digest, seed)`, which binds the seed without revealing it. |
| `scenario` | The synthetic cohort and failure plan, so a replay needs only the manifest, the transcript and the seed. |
| `parameters_digest` | The secure-aggregation parameters derived from the manifest. |
| `lifecycle` | Released [round lifecycle](federated-round-lifecycle.md) states, from `planned` through `preflight`, `collecting` and `aggregating` to `evaluating`, or to `aborted`. |
| `outcome`, `abort` | `released`, or `aborted` with the protocol phase (`enrollment`, `sharing`, `submission`, `unmasking`, `finalization`, `commitment`) and the stable error code that ended the round. |
| `digests` | `sharing_roster`, `masking_roster`, `unmask_request`, `aggregate`, `commitment` and `merkle_root`; `null` when the round ended first. |
| `counts` | `enrolled`, `sharing_roster`, `masking_roster`, `submitted`, `answered`, `contributors`, `recovered` and `excluded`. |
| `rejections` | Rejected messages that did not end the round, as `(code, count)` pairs. |
| `privacy_charge` | The manifest's per-round `epsilon` and `delta` for each contributor, when an aggregate was released under DP noise; `null` otherwise, because an aborted round releases nothing. |
| `participants` | Per synthetic index: `enrolled`, `in_sharing_roster`, `in_masking_roster`, `submitted`, `in_aggregate` and `recovered`, read from what the coordinator accepted. `null` means the round ended before that decision. |
| `checks` | `aggregate_matches_synthetic_sum` (the decoded aggregate equals the plaintext synthetic sum), `commitment_verified` (an auditor recomputes the commitment) and `receipts_verified` (every roster member's inclusion or exclusion receipt verifies). |

A protocol rejection that ends the round is part of the recorded behaviour,
not an error: quorum failures, `dropout_recovery_required`, `reveal_mismatch`,
`threshold_too_low` or `insufficient_shares` are all replayed and compared
like any other outcome.

## Replay and comparison

`replay_round(manifest, transcript, seed=...)` first refuses another manifest
(`manifest_mismatch`) or another seed (`seed_mismatch`). It then runs the
transcript's scenario again and returns a `FederatedReplayComparison`:

- `matches` is true when every recorded field was reproduced, including the
  aggregate and commitment digests.
- `mismatched_fields` lists the dotted paths that differ, such as
  `digests.commitment`, `counts.recovered` or `participants.2.in_aggregate`.
  It never lists values.
- `replayed` is the new transcript, for inspection.

Pass `coordinator_factory` to replay against a candidate coordinator, such as
a subclass under development. It must return a `DropoutRecoveryCoordinator`
for recovery scenarios and a plain `SecureAggregationCoordinator` otherwise
(`invalid_coordinator`).

## Golden transcripts

`tests/fixtures/federated_round_replays.py` holds the synthetic replay
manifest, the fixed replay seed and two golden scenarios: a full plain round,
and a recovery round with every failure kind. Their recorded transcripts are
committed under `tests/fixtures/federated_round_transcripts/`, and the test
suite replays them on every run. A failing golden test means the coordinator's
behaviour changed. When the change is intended, regenerate the transcripts
with `python -m tests.fixtures.federated_round_replays` and review the diff.

## Boundaries

- Replay covers the coordinator protocol and its decisions. It does not train
  a model, and synthetic updates say nothing about model quality.
- Replays never involve real clients, data or seeds. A transcript describes a
  synthetic round only and cannot reproduce a production round's digests.
- Errors raise `FederatedRoundReplayError`, a `ValueError` rooted under
  `OpenMedError`, with a stable `code` from
  `FEDERATED_ROUND_REPLAY_ERROR_CODES` and a value-free message.
