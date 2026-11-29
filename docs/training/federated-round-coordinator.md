# Federated round coordinator

!!! note "Experimental"
    `openmed.training.federated.coordinator` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

`FederatedRoundCoordinator` drives one round, described by a verified
[round manifest](federated-round-manifests.md), through the released
[round lifecycle](federated-round-lifecycle.md) inside the released
[schedule windows](federated-scheduling.md). It owns execution only.
Enrollment, transport, budgets, accounting, aggregation, commitments,
evaluation, evidence and promotion are injected ports, so cryptography,
networking and model training stay with the modules that implement them.
It is a single coordinator with a local journal, not a distributed consensus
service.

```python
from openmed.training.federated.coordinator import (
    FederatedCoordinatorPorts,
    FederatedRoundCoordinator,
)

coordinator = FederatedRoundCoordinator.open(
    round_directory,          # an existing directory owned by this round
    manifest=manifest,        # verified with verify_round_manifest()
    profile=profile,          # the protocol profile the manifest names
    ports=FederatedCoordinatorPorts(
        enrollment=enrollment,
        transport=transport,
        aggregation=aggregation,
        evaluation=evaluation,
        accounting=accountant,  # required when the round adds DP noise
    ),
    clock=utc_clock,          # the only source of time
)
coordinator.advance()   # moves as far as the lifecycle and the clock allow
coordinator.collect()   # one bounded transport poll while collecting
coordinator.promote(decision_ref)  # the only way a round is promoted
```

## Round flow

| Lifecycle state | Window | What `advance()` does |
| --- | --- | --- |
| `planned` | before enrollment | Waits; moves to `preflight` when enrollment opens. |
| `preflight` | enrollment | Enrolls participants once, then at the submission window dispatches training and moves to `collecting`. Fewer enrolled participants than the quorum, or a missed enrollment window, aborts with `quorum_not_met`. |
| `collecting` | update submission | `collect()` accepts contributions. When the window closes, fewer accepted contributions than the quorum abort with `quorum_not_met`; otherwise the round moves to `aggregating`. |
| `aggregating` | aggregation | Recovers dropped clients, reserves site budgets, charges privacy, aggregates and verifies the commitment, in that order, then moves to `evaluating`. Privacy is charged before the aggregate exists. |
| `evaluating` | evaluation | Evaluates the aggregate and records evidence. `passed` waits for `promote()`, `review_required` moves to `held`, `failed` aborts with `quality_gate_failed`. |

A missed aggregation or evaluation deadline aborts with `round_error` and a
detail code; whatever was already charged stays charged. Each abort or hold
records a released reason code and a value-free detail code from
`FEDERATED_COORDINATOR_DETAIL_CODES`. `round_status()` returns the released,
threshold-suppressed [round status](federated-round-status.md) for operators.

`collect()` accepts at most one contribution per enrolled participant, only
inside the update-submission window, up to the cohort maximum, and only when
the update metadata validates against the manifest's update policy. Anything
else is counted, never stored, under a stable code: `not_enrolled`,
`wrong_round`, `invalid_metadata`, `duplicate_contribution`,
`conflicting_contribution`, `collection_full`, `early_contribution`,
`late_contribution` or `invalid_contribution`.

## Operator controls

- `hold(reason)` moves an `evaluating` round to `held`. In any other state it
  suspends the round: the lifecycle state is kept and no work is admitted.
- `release()` returns a `held` round to `evaluating`, or lifts a suspension
  after replaying every unfinished operation.
- `abort(reason)` aborts from any non-terminal state, including a suspension.
  It never contacts a port and never refunds anything.
- `promote(decision_ref)` needs a passed (or reviewed and released)
  evaluation, a promotion port and that port's approval of the decision for
  this aggregate. A round is never promoted any other way. One promotion
  attempt is made per round.

## Durability

State lives in `journal.jsonl` in the round directory: an append-only,
hash-chained JSON Lines file. Every entry is flushed and `fsync`-ed before the
coordinator acts on it, and `lifecycle.json`, the released lifecycle record,
is replaced by atomic rename after each transition. Replaying the journal
rebuilds exactly the same state, and the same inputs and clock produce a
byte-identical journal.

Every port call is bracketed by a started and a committed entry and carries a
deterministic `operation_id`. A port must treat a repeated id as the same
operation and return the same result. After a crash, `open()` replays every
started operation with its original id before it admits new work, so a
charge or an aggregation recorded by the port but not by the journal is
picked up instead of being repeated.

When the outcome of a started operation cannot be established (the port
raised, returned an invalid result, or is missing after a restart) the round
is suspended with `unknown_committed_state`. Nothing is refunded, retried
under a new id or promoted while it is suspended.

A torn final line from a crash is discarded. A journal that fails
verification, or holds an entry or schema version this build does not know,
opens quarantined: the round is held read-only with `journal_corrupt` or
`unknown_committed_state`, and nothing is written.

## Fencing

Each `open()` takes a new fencing `epoch`, and every port request carries it.
Under an advisory lock (POSIX `flock`), each append first checks that nobody
else extended the journal. A coordinator superseded by a later opener is a
stale writer: it is refused with `stale_writer` before it writes, and a port
should reject an epoch lower than one it has already seen for the round.
`collect()` checks the fence before it polls the transport and holds the lock
until every accepted contribution is journaled, so a stale coordinator cannot
drain contributions it is no longer allowed to record.

## Ports

Each port is a `typing.Protocol` that receives a metadata-only
`FederatedPortRequest` (operation, operation id, epoch, manifest digest,
round index, opaque participant references, update digests, aggregate
digest) and returns a value-free result. The issues that implement them:

| Port | Method | Required | Implemented by |
| --- | --- | --- | --- |
| `enrollment` | `enroll()` | yes | Site identity and enrollment (#3210), with the [compatibility matrix](federated-compatibility-matrix.md) (#3215) and the capability preflight (#2982) applied inside it |
| `transport` | `poll()` | yes | Site transport (#3210); the coordinator opens no network connection |
| `training` | `dispatch()` | no | Local adapter trainer at each site (#2823), manifests delivered by signed air-gap transfer (#2837) |
| `dropout_recovery` | `recover()` | no | Secure-aggregation dropout recovery (#2829) |
| `site_budget` | `reserve()` | no | Per-site privacy budgets (#2827) |
| `accounting` | `charge()` | with DP noise | Renyi privacy accountant (#2826) |
| `aggregation` | `aggregate()` | yes | Pairwise masked secure aggregation (#2828) with fixed-point encoding (#3689), mechanism checks (#3688) and the DP mechanism (#3686) |
| `commitment` | `verify()` | no | Aggregate commitments (#2830) |
| `evaluation` | `evaluate()` | yes | Sealed site evaluation (#2876) and drift checks (#2877) |
| `evidence` | `record()` | no | Signed round evidence (#2875) |
| `promotion` | `authorize()` | for `promote()` | Promotion gate (#2880) |

The [acceptance and chaos suite](federated-acceptance-suite.md) wires every
port to the real implementations and runs one seeded multi-site round under
injected failures.

The operator commands (#3698) drive a coordinator through their own
coordinator port; an adapter maps `advance-coordinator`, `hold` and `abort`
onto `advance()`, `hold()` and `abort()`, and reads `lifecycle.json`.

## Port adapters

`openmed.training.federated.coordinator_ports` binds two ports to existing
components:

- `CheckpointedAccountingPort` is the `accounting` port, backed by a durable
  [accountant checkpoint](federated-accountant-checkpoints.md).
  `CheckpointedAccountingPort.for_manifest(accountant, manifest,
  sampling_rate=...)` records the round as `subsampled_gaussian` with the
  manifest's clipping norm and noise multiplier, for the Renyi checkpoint
  accountant. The round is reserved, and charged, once per manifest; a replay
  with the same operation id after a crash returns the stored reservation
  instead of charging again. Participant references never reach the
  accountant. A definite refusal (`budget_exceeded`,
  `uncertain_spend_unreconciled`, `history_limit_reached`) aborts the round;
  an unknown store outcome raises, so the round is suspended. Call
  `settle_finished_round(coordinator.status())` once the round is promoted or
  aborted: the checkpoint refuses the next round until the previous one is
  settled.
- `PurgeGatedPromotionPort(inner, purge)` wraps the `promotion` port so it
  authorises only after the round's coordinator
  [artifact purge](../security/deletion-plans.md#federated-round-purges)
  completed under the `commitment_recorded` trigger. The coordinator makes one promotion attempt
  per round, so promote through `promote_after_purge(coordinator, purge,
  decision_ref)`, which applies `finalize_federated_round` to the round's
  lifecycle before the attempt is journaled and raises
  `FederatedPurgeBlockedError` while the purge is pending.

## Errors and privacy

Refusals raise `FederatedCoordinatorError`, a `RuntimeError` rooted under
`OpenMedError`, with a stable `code` from `FEDERATED_COORDINATOR_ERROR_CODES`
and a message that never contains submitted values or a port's exception
text. The journal, status and reports hold only codes, counts, opaque
`sha256:` participant references, digests and the fencing epoch: no site
name, path, endpoint, example, tensor or metric value.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_coordinator.py tests/unit/training/federated/test_coordinator_recovery.py tests/integration/test_federated_coordinator_restart.py -q
```
