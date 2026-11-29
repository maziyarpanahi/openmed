# Federated acceptance and chaos suite

!!! note "Experimental"
    Private learning is experimental until general availability, targeted for
    OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

The acceptance suite runs one seeded federation of six synthetic sites and a
[durable coordinator](federated-round-coordinator.md) through the real
private-learning modules, then injects failures and attacks. It is the system
test behind the private-learning readiness claim: every module is exercised
together, and every injected violation must fail closed without exposing site
or client data. Nothing in it touches real data, the network or a wall clock.

```sh
uv run --frozen --extra dev python -m pytest tests/integration/training/test_federated_round_chaos.py -q
uv run --frozen --extra dev python scripts/run_federated_acceptance.py
```

The script runs the acceptance plan (one dropout after key sharing, plus an
envelope stream that is reordered, replayed and re-sent) in a temporary
directory and prints one line of JSON with digests, counts, states and
reason codes only. Two environments that print the same line ran the same
seeded round to the same aggregate and evidence commitments. The test file
pins those commitments, so every CI platform compares against them, and the
suite also runs in the Windows and macOS portability jobs of pull requests.

## What one round runs

| Step | Coordinator port | Implementation |
| --- | --- | --- |
| Mechanism check | before the round | [Mechanism compatibility](federated-mechanism-compatibility.md): masked sum, client clipping, distributed noise (#3688) |
| Enrollment | `enrollment` | [Site identity](federated-site-lifecycle.md) credentials and envelope verification (#3210), [consent withdrawal](../compliance/governance/consent-withdrawal.md) and the [training-use policy](../compliance/governance/private-training-policies.md) (#2872, #2873), the [compatibility matrix](federated-compatibility-matrix.md) (#3215) |
| Local training | `training` | [Local adapter trainer](federated-local-adapter-training.md) with L2 clipping (#2823), the [fixed-point codec](federated-fixed-point-codec.md) (#3689), a distributed [DP noise share](federated-dp-mechanism.md) (#3686), [pairwise masking](federated-secure-aggregation.md) (#2828), a signed envelope (#3210) |
| Collection | `transport` | Envelope verification and replay protection (#3210), the import check (#3215), released update metadata, masked-update parsing (#2828) |
| Dropout recovery | `dropout_recovery` | [Shamir share recovery](federated-dropout-recovery.md) (#2829) |
| Site budgets | `site_budget` | [All-or-nothing site reservations](../private-learning/site-budget-allocation.md) (#2827) over the Renyi accountant |
| Accounting | `accounting` | The DP mechanism's release authorization (#3686) charging the [Renyi accountant](../private-learning/rdp-accounting.md) (#2826), with a durable ledger |
| Aggregation | `aggregation` | Masked-sum finalization (#2828, #2829) decoded by the codec (#3689) |
| Commitment | `commitment` | [Aggregate commitments](federated-aggregate-commitments.md) (#2830) |
| Evaluation | `evaluation` | [Sealed site evaluation](../evaluation/sealed-federated-evaluation.md) (#2876) and [cross-site drift](../evaluation/cross-site-drift.md) (#2877) |
| Evidence | `evidence` | [Signed private-round evidence](../compliance/assurance/private-round-evidence.md) (#2875, #5310) |
| Promotion | `promotion` | A [promotion decision](../evaluation/private-model-promotion.md) made by an explicit review and verified by the port (#2880) |

The [contribution verifier](federated-contribution-verification.md) (#2831)
and the [update allowlist](federated-update-allowlists.md) (#2824) need
individual updates, which masking hides, so the mechanism matrix forbids
per-client scoring in a masked round. The suite runs them in a separate
plaintext lane on clipped, noise-free updates.

## Stand-ins

These pieces are not in the tree or are, by design, outside OpenMed:

- **Training backend.** The trainer ships no framework backend, so a
  pure-arithmetic session produces each delta. The clipping hook is
  suite-local because update clipping (#2825) is a contributor PR.
- **Noise randomness.** Each site draws its share with the exact discrete
  Gaussian sampler (#4213) over the DP mechanism's seeded test randomness, so
  the run is reproducible and its evidence is marked `eligible: false` with
  `test_randomness`. The promotion gate holds a round on ineligible DP
  evidence, so the review accepts this one stand-in explicitly
  (`accept_seeded_dp=True`, the default) and reports any other ineligibility
  unchanged; with `accept_seeded_dp=False` the round is held with
  `privacy.privacy_account_ineligible`.
- **Evaluated model.** Adapter materialization (#3690) is not in the tree, so
  the candidate checkpoint digest is derived from the aggregate digest and the
  sealed sites score a fake model.
- **Promotion inputs.** The environment lock (#2878) and licence evidence
  are placeholders; the operator's approval is a test object. Checkpoint
  lineage is the real lineage graph (#2835) from the base model through the
  round manifest and aggregate to the stand-in candidate, adapted with
  `checkpoint_lineage_evidence()`.
- **Durable services.** The accountant's ledger is a JSON file in the run
  directory. Port state survives a coordinator restart, as separate services
  would.

## Injected failures

| Injection | Expected outcome |
| --- | --- |
| Envelopes reordered, replayed byte for byte, and re-sent | Replays rejected with `replayed_message`, re-sends counted as duplicates; aggregate, commitment and evidence unchanged |
| One site drops after sharing its seeds | Recovered from shares; promoted with five contributions |
| Two sites drop | Aborted with `quorum_not_met` before any privacy charge |
| Coordinator dies after the privacy charge is durable | Reopened, the charge is replayed with its operation id and not repeated; same commitments |
| Update for another model, unknown metadata schema, truncated masked update, tampered envelope | Rejected with `invalid_metadata`, `unknown_version`, `invalid_json` or `payload_digest_mismatch`; the site is recovered as a dropout |
| Scaled, sign-flipped, non-finite or extra-parameter plaintext update | Quarantined by the verifier or the allowlist |
| Per-client scoring under masking | Refused before the round with `individual_updates_unavailable` |
| Consent withdrawn, identity revoked, unsupported protocol version | Excluded at enrollment with `data_use_denied`, `revoked_participant` or `unsupported_protocol_version` |
| Federation budget exhausted | Aborted with `privacy_gate_failed` before aggregation; nothing charged |
| One site's budget too small | The whole reservation is refused; nothing charged |
| Aggregate differs from its commitment | Aborted with `commitment_failed`; the privacy charge is kept, never refunded |
| Stored round evidence edited | Verification returns `signature_mismatch`, the gate holds, and the round is not promoted |
| No approval, or degraded evaluation | Held or aborted; never promoted |
| Seeded DP evidence without the stand-in accepted | Held with `privacy.privacy_account_ineligible`; never promoted |

After each case the suite scans the journal, ledgers, receipts, consent
register, evidence, drift report, decision, status and summary for the shared
forbidden-field sentinels and for every synthetic site label and example.
