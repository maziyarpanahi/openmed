# Site privacy-budget allocation

!!! warning "Experimental"
    `openmed.training.federated.site_budget` is part of the experimental
    private-learning API (GA target 7.0). It may change in a minor release;
    see the experimental level in the
    [API deprecation policy](../compliance/api-deprecation-policy.md#experimental-apis).

Sites in a private-training federation join under different consent and
governance constraints, so each carries its own privacy-budget ceiling.
`SiteBudgetAllocator` enforces those ceilings per site, reserves a round's
privacy cost for every participating site at once, and prevents concurrent
rounds from reserving the same remaining budget twice. Sites are known only by
opaque references, and no population detail is accepted or reported.

This is an accounting gate. It does not choose a privacy mechanism, prove an
accountant's epsilon or certify compliance.

## Ceilings and site references

```python
from openmed.training.federated.site_budget import (
    SiteBudgetAllocator,
    SiteBudgetCeiling,
    derive_site_ref,
)

site_a = derive_site_ref(federation_key, "local label")  # HMAC, label stays local
allocator = SiteBudgetAllocator(
    [
        SiteBudgetCeiling(site_a, epsilon=4.0, delta=1e-6, valid_until_round=200),
        SiteBudgetCeiling(site_b, epsilon=2.0, delta=1e-6),
    ]
)
```

A ceiling is a lifetime epsilon, the largest delta the site accepts, and an
optional last round. Ceilings are validated with the same rules as
`openmed.risk.privacy_budget.ReleaseContextPrivacyBudget`. Site references are
`sha256:` strings; `derive_site_ref` keys them with a federation secret so they
cannot be enumerated from a list of site names.

## Accountants

The allocator asks a privacy accountant what a round costs each site. The
round-aware [Renyi accountant](rdp-accounting.md) plugs in through the
`SiteRoundAccountant` protocol, adapted by
`openmed.training.federated.rdp_adapters.RenyiSiteAccountant`:

| Member | Meaning |
| --- | --- |
| `delta` | Delta at which epsilon is reported; must not exceed the site's ceiling delta. |
| `epsilon_spent()` | Composed epsilon of the rounds the site completed. |
| `epsilon_projected(round_indices)` | Composed epsilon if the site also joins these rounds. |

For each site, the allocator projects the site's pending rounds plus the
candidate together, so concurrent reservations follow the accountant's joint
composition instead of adding per-round epsilons. The reservation is the
increase over the site's consumed and pending epsilon.

## Reserve, commit, release, expire

```python
receipt = allocator.reserve(
    round_ref="sha256:<round manifest digest>",
    round_index=12,
    participants={site_a: accountant_a, site_b: accountant_b},
    expires_after_round=12,
)
# ... run the round ...
allocator.commit(receipt.round_ref)
```

- `reserve` is all-or-nothing: if any site is refused, nothing is reserved and
  `SiteBudgetRefused` carries a refusal receipt naming each site's reason.
- `commit` consumes the reservation once the round ran.
- `release` returns it, only for a round in which no site computed an update.
- `expire(current_round)` charges any reservation past its deadline in full,
  because the ledger cannot prove the round did not run. Record that round in
  the site's accountant as well.

A reservation is refused per site for `unknown_site`, `ceiling_expired`,
`round_index_reused`, `accountant_failed`, `accountant_invalid` (non-finite or
negative values), `accountant_non_monotonic` (projection below spend),
`accountant_out_of_sync` (the accountant forgot rounds the ledger already
charged), `delta_exceeds_ceiling` or `epsilon_exceeds_ceiling`. A round
reference can be reserved only once (`duplicate_round`), and a round index is
refused for a site that is already pending or was charged for it
(`round_index_reused`). Sums use exact decimal arithmetic, and all operations
hold one lock.

Each reservation records the epsilon it adds over the site's consumed and
pending budget when it is made. If you release a reservation while a later
reservation of the same site is still pending, the later amount was computed
with the released round included, so the ledger under-reports that site's
consumed epsilon until its next reservation refreshes the baseline from the
accountant. Admission never depends on these amounts: every reservation is
checked against the accountant's joint projection of the site's rounds.

## Receipts and snapshots

Every reservation, commit, release, expiry and refusal appends a
`SiteBudgetReceipt`: sequence, event, opaque round reference, round index, one
entry per site (opaque reference, epsilon, reason code), the refusal code and
the previous receipt's digest. `verify_receipt_chain` detects a missing,
reordered or edited receipt, and `SiteBudgetReceipt.from_dict` recomputes each
digest. Receipts never hold site names, record counts, sampling rates or
accountant inputs, and errors carry codes and counts only.

`to_budget_snapshot()` exports consumed epsilon and ceilings as an
`openmed.risk.budget_migration.BudgetLedgerSnapshot`. Comparing two snapshots
with `verify_budget_migration` fails when consumed budget decreased or a ceiling
grew, so a rolled-back or re-created ledger is caught. Pending reservations are
not part of the snapshot.
