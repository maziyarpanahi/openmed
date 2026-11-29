# Federated round operator commands

!!! warning "Experimental"
    `openmed training round` is part of the experimental private-learning
    feature. It operates only on local records you pass explicitly and makes
    no network call of its own.

`openmed training round` binds the federated metadata contracts
([lifecycle](federated-round-lifecycle.md), [schedule](federated-scheduling.md),
[status](federated-round-status.md) and
[update metadata](federated-update-metadata.md)) to seven local commands. Every
command accepts `--json` and emits the standard
[machine envelope](../cli/machine-contract.md).

| Command | Effect | Needs |
| --- | --- | --- |
| `plan` | None; optionally writes a new `planned` lifecycle record | `--schedule` |
| `inspect` | None | `--lifecycle` |
| `run-client` | Calls the injected client runner | approval, client runner |
| `advance-coordinator` | Calls the injected coordinator, writes the confirmed state | approval, coordinator |
| `hold` | Moves an `evaluating` round to `held` | approval |
| `abort` | Moves a round that has not finished to `aborted` | approval |
| `evidence` | Calls the injected signed-evidence exporter | evidence exporter |

## Read-only commands

`plan` and `inspect` never call a lifecycle service, so neither can start
training, submit an update or contact another site.

```sh
openmed training round plan --schedule schedule.json --json
openmed training round inspect --lifecycle round.json --schedule schedule.json --json
```

`plan` reports the active and next schedule phase, whether the schedule has
finished (`stale`), and the remaining forward path from the current state. It
exits `1` with outcome `check_failed` when the schedule has finished or the
round is held or terminal. With `--output` it writes a new `planned`
lifecycle record and refuses to overwrite an existing file.

`inspect` reports the state, whether it is terminal or resumable, the allowed
transitions and the `lifecycle_digest`. Given `--participants`,
`--completed` and `--quorum` (plus `--aggregate-digest` and `--reason` where
they apply) it also emits the bounded
[round status](federated-round-status.md) record; counts below
`--minimum-group-size` (default `5`) are suppressed.

Both commands evaluate the schedule at `--at` (a canonical UTC timestamp such
as `2026-09-02T12:00:00Z`) or at the current UTC time.

## Effects need the inspected digest

`run-client`, `advance-coordinator`, `hold` and `abort` require
`--approve-lifecycle` set to the `lifecycle_digest` that `inspect` reported.
A command whose approval does not match the current record fails with
`federated_approval_mismatch`, so an approval given for one state cannot be
used once the round has moved to another state. When a command writes the
next state back to the record, it re-reads the record first and fails with
`federated_manifest_stale` if the record changed while the service was
running.

The lifecycle record holds only its schema version and state, so the digest
confirms which state the operator inspected; it is not a credential. It does
not name the round, the action or the other inputs: every round in the same
state has the same digest, and so does a round that returns to a state (for
example from `held` back to `evaluating`). Operator authority beyond that
confirmation belongs to the injected services.

Before any service runs, the commands validate the lifecycle, schedule, update
policy and update metadata, refuse terminal rounds, illegal transitions and
finished schedules, and ask the service to preflight the operation. A preflight
that reports an unavailable adapter, an exhausted privacy budget or a stale
manifest stops the command with `federated_adapter_unavailable`,
`federated_budget_exhausted` or `federated_manifest_stale`.

`run-client` needs a `collecting` round inside the `update_submission` window.
`advance-coordinator --to` moves one state forward (or `held` back to
`evaluating`). It never promotes: `--to promoted` fails with
`federated_promotion_unavailable` because promotion needs a private-model
promotion decision. Use `hold` and `abort` for those transitions.

## Interruptions and egress

A service reports `completed`, `interrupted` or `aborted`. Only `completed`
exits `0`. `interrupted` and `aborted` exit `1` with outcome `refused`, and
`resumable` says whether the round can continue. If the command is interrupted
before the service answers, it reports `interrupted` with
`state_confirmed: false` and leaves the record untouched.

No command publishes a model. A service result that claims a publication is
rejected with `federated_service_result_invalid`. A service may submit an
update or message another site only when the operator passes `--allow-egress`;
otherwise any reported egress is rejected the same way.

## Services and availability

The commands call services that are injected by an embedding application
through `openmed.cli.training_rounds.run_training_round_cli(argv, services=...)`
with a `FederatedRoundServices` instance. The plain `openmed` console script
has none. Until a client runner, round coordinator and signed-evidence exporter
are available:

- `run-client` fails with `federated_client_unavailable`;
- `advance-coordinator` fails with `federated_coordinator_unavailable`;
- `evidence` fails with `federated_evidence_unavailable`;
- `hold` and `abort` update only the lifecycle record you pass
  (`applied_by: "local_record"`) and notify no site.

`openmed.cli.training_round_client.FederatedClientRunnerPort` is the client
service for `run-client`, backed by the
[federated client runner](federated-client-runner.md). It builds the runner
itself, from the runner's ports and an `offer_for(request)` callable that
returns the round offer the site received. Its preflight reports
`manifest_stale` when the schedule or update policy you inspected is not the
offer's, or the stored round saw manifest drift; `budget_exhausted` after the
site declined for its budget; and `adapter_unavailable` when no offer can be
resolved. Without `--allow-egress` the runner still trains and seals its
update, but the port's submission gate stays closed, so the round reports
`interrupted` with `egress_count: 0`; running again with `--allow-egress`
sends the same sealed bytes without training again. A submitted update reports
`completed`, and a declined, aborted or expired client round reports `aborted`.
The reported state is always the state you approved: a site never moves the
federation's lifecycle.

## Output

The `data` object carries `schema_version`
(`openmed.cli.training_round.v1`), the action, states, phases, controlled
reason codes, counts at or above the minimum group size and `sha256:`
digests. It never contains file paths, timestamps, identifiers, update values
or exception text. Error messages are fixed per code.

| Code | Exit |
| --- | --- |
| `federated_input_unreadable`, `federated_lifecycle_invalid`, `federated_schedule_invalid`, `federated_update_policy_invalid`, `federated_update_invalid`, `federated_timestamp_invalid`, `federated_status_invalid`, `federated_approval_required` | `2` |
| `federated_approval_mismatch`, `federated_round_terminal`, `federated_transition_invalid`, `federated_promotion_unavailable`, `federated_phase_mismatch`, `federated_manifest_stale`, `federated_adapter_unavailable`, `federated_budget_exhausted`, `federated_client_unavailable`, `federated_coordinator_unavailable`, `federated_evidence_unavailable`, `federated_service_failed`, `federated_service_result_invalid`, `federated_output_exists`, `federated_output_unwritable` | `1` |

The update policy file passed to `run-client` holds the coordinator's trusted
expectations: `model_digest`, `parameters` (each with `name`, `shape` and
`dtype`) and optionally `adapter_format`, `require_clipped` and
`max_total_elements`.
