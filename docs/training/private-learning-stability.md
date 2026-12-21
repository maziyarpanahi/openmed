# Private-learning stability

Private learning is an **experimental** capability. OpenMed ships its
metadata contracts as stable APIs, while the federated execution, differential
privacy, secure aggregation and federation governance modules keep the
experimental label until independent evidence closes the general-availability
(GA) criteria below.

!!! warning "A version tag does not graduate the API"
    Evidence from outside parties gates the stability label, and the maintainer
    signs off the release that graduates it. A release number, a milestone or a
    shipped example never promotes these modules to stable on its own.

## Current level

| Surface | Level | Scope |
| --- | --- | --- |
| Private-learning metadata contracts | Stable | Seven metadata-only modules released between v2.3.0 and v3.1.0 |
| Private-learning execution, DP, secure aggregation and federation governance | Experimental | Federated and differentially private adapter training, secure aggregation, federation identity and governance, independent evaluation and reproducible promotion evidence, tracked by the [v4.2 private-learning release plan](https://github.com/maziyarpanahi/openmed/issues/4252) as an optional experimental capability |

Both levels keep OpenMed's privacy defaults, and experimental status never
relaxes them: they are local-first, add no telemetry or mandatory network
call, and keep errors, logs, caches and reports free of raw PHI and input
values.

## What experimental means

The experimental modules live in the `openmed.training.federated` and
`openmed.compliance.governance` packages. Each module declares
`__openmed_stability__` with level `experimental`, feature `private_learning`
and GA target `7.0`, and `openmed.training.PRIVATE_LEARNING_STABILITY` exposes
the same declaration. Calling a decorated entry point emits one
`OpenMedExperimentalWarning` (a `UserWarning`) per feature per process;
importing a module never warns.

Until GA, a minor release may rename, change or remove an experimental API,
its error codes or its serialized records without a deprecation cycle. Each
such break has a `CHANGELOG.md` entry that starts with
`Experimental (private_learning):`. A patch release does not break an
experimental API except to fix a security or privacy defect. The
[API deprecation policy](../compliance/api-deprecation-policy.md) defines the
experimental level, the warning filters and how a feature graduates.

## What stays stable

The metadata contracts keep their normal SemVer guarantees: a name exported
from these modules changes only through the
[deprecation policy](../release/semver-and-channels.md) and a migration guide.
They were released as follows.

| Module | Contract | First released | Guide |
| --- | --- | --- | --- |
| `openmed/training/federated_round.py` | Round lifecycle state machine, schema `openmed.training.federated_round.v1` | v2.3.0 | [Federated round lifecycle](federated-round-lifecycle.md) |
| `openmed/training/federated_schedule.py` | Ordered schedule windows, schema `openmed.training.federated_schedule.v1` | v2.5.0 | [Federated round scheduling](federated-scheduling.md) |
| `openmed/training/federated_status.py` | Operator status summary with suppression, schema `openmed.training.federated_status.v1` | v2.5.0 | [Federated round status](federated-round-status.md) |
| `openmed/training/federated_update_metadata.py` | Dense update metadata envelope, schema `openmed.training.federated_update_metadata.v1` | v2.5.0 | [Federated update metadata](federated-update-metadata.md) |
| `openmed/training/federated_metrics.py` | Aggregate metric envelopes, schema `openmed.training.federated_metric.v1` | v2.5.0 | [Federated aggregate metrics](federated-metrics.md) |
| `openmed/training/federated_schema_fingerprint.py` | Domain-separated update schema fingerprints, `openmed.training.federated_schema_fingerprint.v1` | v3.0.0 | [Federated update schema fingerprints](federated-schema-fingerprints.md) |
| `openmed/training/private_training_schemas.py` | Catalog of self-contained Draft 2020-12 schemas with `urn:openmed:training:` identifiers | v3.1.0 | [Private-training JSON schemas](private-training-schemas.md) |

These modules validate and serialize metadata. They do not decide whether a
privacy or quality gate passes, and they do not run training.

## GA criteria

Three outside gates decide when private learning becomes stable. All three
criteria are open. The linked v4.2 issues deliver what each criterion needs
from this repository: a sealed-evaluation client, the study pre-registration
and a draft threat model and protocol profile. Closing one of those issues does
not meet its criterion. A criterion is met only when outside parties produce the
evidence and the v7.0 verifiers below accept it.

| Criterion | Issue | Evidence that meets it |
| --- | --- | --- |
| Sealed evaluation at independent clinical sites | [#2876](https://github.com/maziyarpanahi/openmed/issues/2876) | A signed immutable model evaluated against local holdouts with no network egress, returning signed aggregates, uncertainty and environment digests while cases stay at the evaluator |
| Reviewed threat model and protocol profile | [#3209](https://github.com/maziyarpanahi/openmed/issues/3209) | Explicit adversaries, trust assumptions, approved cryptographic primitives, key lifecycle and review criteria, with residual risks and validation evidence named for every security claim |
| Pre-registered DP utility study | [#3212](https://github.com/maziyarpanahi/openmed/issues/3212) | Pre-registered epsilon and delta bands, accounting assumptions, tasks, datasets, seeds, utility and leakage metrics, language and fairness slices, stopping rules and non-compensable gates |

## v7.0 tracking

General availability is targeted for **v7.0**. The work that declares and
verifies the evidence for the three criteria is tracked in the v7.0 milestone:

- [#4455](https://github.com/maziyarpanahi/openmed/issues/4455) declares the
  evidence each GA item needs and how it is verified.
- [#4456](https://github.com/maziyarpanahi/openmed/issues/4456) runs that
  evidence through its verifiers before the gate may report a stable label.
- [#4465](https://github.com/maziyarpanahi/openmed/issues/4465) blocks a stable
  marker in releases that lack re-verified GA evidence for the exact commit.
- [#4471](https://github.com/maziyarpanahi/openmed/issues/4471) promotes the
  federated API from experimental to stable in the public-API baseline.

The label follows the evidence, not the version number. Accepted evidence for
the release commit makes private learning a GA candidate. It graduates only in
a release the maintainer signs off, which removes the experimental markers and
adds the APIs to the public-API baseline. A release that still carries the
experimental marker passes those checks; a release that claims stable without
the evidence fails them. The 7.0 target is a plan, not a promise: if the
criteria are not met by then, a changelog entry moves the target.

## What the label does not claim

- It is not clinical validation. The
  [clinical validation protocol](../clinical-validation-protocol.md) governs
  studies run against user-supplied labeled data, and no private-learning
  artifact has completed one.
- It is not a compliance certification. OpenMed does not self-certify; see the
  [compliance posture](../compliance.md). A threat model or a privacy budget
  estimate is evidence for your own review, not a substitute for it.
- It is not a production federated-system guarantee. The draft threat model
  under review in [#3209](https://github.com/maziyarpanahi/openmed/issues/3209)
  covers collusion, dropout and federation governance for protocol profile v1,
  which includes no secure aggregation; adding secure aggregation needs a new
  protocol version and an update to that model. None of this carries a
  formal-verification claim.
- It is not a model-quality claim. Federated utility numbers stay qualified by
  their site, slice and budget, and the DP utility study in
  [#3212](https://github.com/maziyarpanahi/openmed/issues/3212) is the gate for
  publishing them as stable.

## Using an experimental surface

Pin the package, keep private learning out of a clinical production path until
your own validation covers the deployment, and read the metadata contract
guides above before relying on an artifact. Report a leak or a bypass privately
through the [disclosure policy](../security/disclosure-policy.md), never in a
public issue.
