# Federated-learning threat model (draft for review)

!!! warning "Draft for independent review"
    This threat model has **not** been independently reviewed. It is published
    so that a reviewer has a concrete document to assess. An independent review
    of this model and of the [protocol profile](../training/federated-protocol-profile.md)
    is a general-availability criterion for private learning, which is
    experimental and targeted for GA in OpenMed 7.0. Nothing on this page
    claims formal verification, production security, or regulatory approval.

The page covers protocol profile `v1` for experimental private learning. That
includes the profile in `openmed/training/federated/protocol.py`, the released
metadata contracts in `openmed/training/federated_*.py`, and the execution and
governance modules planned for `openmed.training.federated` and
`openmed.compliance.governance`. Transport security, site infrastructure
hardening, and clinical validity are outside its scope. So is the software
supply chain (the integrity of OpenMed, its dependencies, and the base model
weights), which the training environment lock (#2878) and release provenance
address rather than this protocol.

## Protected assets

| Asset | Description |
| --- | --- |
| A1 site data | Records, examples, and labels held by a site. They never leave it. |
| A2 client updates | Adapter deltas a site submits. They can reveal training data through inversion or membership inference. |
| A3 aggregate model | The aggregated adapter and the checkpoints derived from it. |
| A4 signing keys | Each site's Ed25519 signing key, and the operator key of the identity authority that signs enrollment records (#3210). |
| A5 round metadata | Participation, counts, timing, and state, which can reveal which sites took part. |
| A6 evidence | Manifests, digests, and audit records used to reproduce and review a round. |

## Trust assumptions

Every claim below depends on these assumptions. Their identifiers match
`FederatedTrustAssumption`, and every v1 profile must declare all of them.

| Assumption | Statement | If it fails |
| --- | --- | --- |
| `site_retains_raw_data` | Sites run training locally and send only updates and metadata. | A1 is exposed directly; no control here applies. |
| `site_holds_signing_key` | Each site generates and keeps its own signing key; OpenMed never holds it. | A forged site can submit updates under that site's identity. |
| `coordinator_honest_but_curious` | The coordinator follows the protocol but may inspect what it receives. | A malicious coordinator can target individual sites; see `coordinator_compromise`. |
| `pinned_base_model` | Every participant trains the same base model, identified by digest. | Updates are not comparable and validation is meaningless. |
| `authenticated_transport` | Transport authenticity and confidentiality are provided outside OpenMed, for example by TLS. | A network attacker can read or inject traffic. |
| `collusion_below_group_threshold` | Fewer independent parties collude than the minimum group size used for releases. Every site identity one party controls counts as colluding, so the bound holds only when an operator-controlled enrollment authority verifies out of band that each enrolled site is a distinct organization. | Colluders, or one party holding several site identities (Sybil sites), can subtract their own contributions and isolate a target. |
| `loosely_synchronized_clocks` | Participant clocks agree within the round's phase windows. | Submissions can fall outside windows and rounds can stall. |

## Adversaries

- **Honest-but-curious clients** follow the protocol and try to learn about
  other sites from what they receive.
- **Malicious clients** deviate arbitrarily. They send malformed, oversized,
  or poisoned updates, or try to smuggle data through metadata.
- **A compromised coordinator** sees every submission and controls
  aggregation and release. A passive one only inspects what it receives; an
  active one also deviates from the protocol. Both are covered by
  `coordinator_compromise`.
- **Colluding parties** are several clients, possibly together with the
  coordinator.
- **Sybil operators** control several enrolled site identities, or a
  coordinator enrolls fabricated sites (`collusion`).
- **Model consumers** receive the released model, checkpoints, or metrics
  and probe them for training data (`honest_but_curious_client`).
- **Network attackers** replay or downgrade messages when the transport
  assumption is weakened.

## Threat register

Identifiers match `FederatedThreat`, and every v1 profile declares all of
them. The evidence column names the deterministic synthetic tests that cover
a threat today. Where no such test can establish the claim, it names the
external review gate.

| Threat | Assumptions | Protected assets | Controls | Residual risk | Evidence |
| --- | --- | --- | --- | --- | --- |
| `honest_but_curious_client` | `site_retains_raw_data`, `collusion_below_group_threshold` | A1, A5 | Counts and metrics below the minimum group size are suppressed (`minimum_group_threshold`). Optional L2 clipping bounds each site's influence, and optional Gaussian noise after clipping adds differential privacy. | Without noise, the released model can still memorize site data, and model consumers can probe it with membership-inference or extraction attacks. Thresholds do not compose: without noise, two releases whose rosters differ by one site reveal that site's contribution to anyone who sees both, even when each release meets the minimum group size. Declared noise is composed across rounds by the privacy accountant (#2826) and per-site budgets (#2827), and repeated metric releases are controlled separately (#3697). Leakage is not measured until the pre-registered DP utility study (#3212). | `tests/unit/training/test_federated_status.py`, `tests/unit/training/test_federated_metrics.py`, and the external review gate |
| `malicious_client` | `pinned_base_model` | A3, A6 | Update metadata is checked against an independently supplied coordinator policy: model digest, parameter names, shapes, dtypes, element budget, and the clipping declaration (`parameter_allowlist`). | Metadata checks do not read tensor values. Value checks and quarantine are planned with the update allowlist (#2824). | `tests/unit/training/test_federated_update_metadata.py`, `tests/unit/training/test_private_learning_forbidden_fields.py` |
| `coordinator_compromise` | `coordinator_honest_but_curious`, `site_holds_signing_key` | A1, A2, A3, A5, A6 | Sites keep their own keys, so the coordinator cannot forge site submissions. Release suppression below the minimum group size is applied by the coordinator itself and does not hold against this adversary. | High. Protocol v1 has no secure aggregation, so a compromised coordinator sees every individual update and can run gradient-inversion or membership-inference attacks on it; noise added only to the aggregate does not protect an individual update. An active coordinator can also show different manifests, rosters, or global models to different sites (equivocation); send a global model crafted so that one site's update reveals its data; run a round whose only honest participant is the target, with every other contribution chosen or dropped by the coordinator; misstate privacy parameters; and write false evidence. A site detects a changed profile or base model only when it takes their digests from a source other than the coordinator, such as the federation's governance records. v1 has no cross-site consistency check and no verifiable aggregation. | External review gate |
| `collusion` | `collusion_below_group_threshold` | A1, A2 | Minimum group threshold for releases. Optional Gaussian noise after clipping. Sites enroll through an operator-controlled authority (#3210). | Without noise, colluding clients and the coordinator can isolate one site's contribution. OpenMed cannot check that two site identities belong to different organizations, so one party holding several identities (Sybil sites), or a coordinator that enrolls fabricated sites, can meet the minimum group size alone. | External review gate |
| `dropout` | `loosely_synchronized_clocks` | A3, A5 | The round status reports quorum without exact sub-threshold counts. Phase windows are bounded, and a round can be held or aborted. | A round that cannot reach quorum produces no model, which costs time but releases nothing. | `tests/unit/training/test_federated_status.py`, `tests/unit/training/test_federated_round.py` |
| `replay` | `authenticated_transport`, `site_holds_signing_key` | A3, A6 | Profiles and later manifests are identified by a domain-separated SHA-256 digest (`sha256_digest`) and verified against a trusted reference. Participant envelopes are Ed25519-signed and bound to the round, recipient, a per-sender sequence number, a nonce and a validity window, and each receiver rejects a repeated nonce or sequence (`openmed.training.federated.transport`). Signed artifact transfer is planned separately (#2837). | Replay protection holds per receiver and per round; a receiver that restarts mid-round loses its seen-message set. | `tests/unit/training/federated/test_protocol_profile.py`, `tests/integration/training/test_federated_site_identity.py`, and the external review gate |
| `downgrade` | `authenticated_transport` | A3, A6 | The protocol and profile schema versions are closed sets, every v1 profile must allow the required mechanisms, and a weaker profile has a different digest. Enrollments are bound to one profile digest, and round credentials and envelopes for any other version or profile are rejected. | A future protocol version must keep the closed-set rule. | `tests/unit/training/federated/test_protocol_profile.py`, `tests/integration/training/test_federated_site_identity.py` |
| `metadata_leakage` | `site_retains_raw_data` | A1, A5 | Strict field sets reject site identifiers, paths, endpoints, examples, tensors, and free text. Errors are value-free, and counts are banded or suppressed. | Timing and participation patterns visible to the coordinator are not hidden. | `tests/unit/training/test_private_learning_forbidden_fields.py`, `tests/unit/training/federated/test_protocol_profile.py` |
| `model_poisoning` | `pinned_base_model` | A3 | The parameter allowlist limits what an update can touch. Optional clipping bounds the norm of each update. | A single client can still plant a bounded-norm backdoor, because v1 has no robust aggregation (planned in #2832). | External review gate |
| `key_compromise` | `site_holds_signing_key` | A4, A6 | Keys are generated and held at each site and are never bundled, logged, or serialized by OpenMed. Rotation (signed by the old and new key), revocation and offboarding are authority-signed, append-only ledger records checked before every message, and a key can never be enrolled twice (`openmed.training.federated.identity`). | A stolen key can sign submissions until its revocation reaches each receiver's ledger. | `tests/integration/training/test_federated_site_identity.py`, and the external review gate |
| `availability` | `loosely_synchronized_clocks` | A3, A5 | JSON inputs and phase durations are bounded. Invalid input fails closed before any work, and rounds have held and aborted states. | A flood of well-formed submissions is limited only by deployment controls outside OpenMed. | `tests/unit/training/test_federated_schedule.py`, `tests/unit/training/test_federated_round.py` |

## Cryptography and dependencies

Custom cryptographic primitives are prohibited. A mechanism that needs
cryptography uses only the implementations in
`FEDERATED_CRYPTOGRAPHIC_PRIMITIVES`:

| Mechanism | Implementation | Requirement | License |
| --- | --- | --- | --- |
| `sha256_digest` | `hashlib` | Python standard library | PSF-2.0 |
| `ed25519_signature` | `cryptography.hazmat.primitives.asymmetric.ed25519` | `cryptography>=50,<51`, installed by the optional `openmed[federated]` extra | Apache-2.0 OR BSD-3-Clause |

Private-learning modules may import cryptography only from `hashlib`, `hmac`
(for constant-time comparison), `secrets`, and `cryptography`. A structural
test scans every module in the experimental packages and fails on other
known cryptography libraries. Site identity also uses X25519 key agreement
and HKDF-SHA256 from the same `cryptography` package; they are not yet
catalogued as profile mechanisms. Copyleft or source-available cryptography
libraries are not allowed in the core package or the `federated` extra. Protocol
v1 includes no secure-aggregation or homomorphic-encryption library. Adding one
requires a new protocol version, a reviewed dependency, and an update to this
model.

The experimental secure-aggregation work planned for v4.2 (pairwise masking
#2828, dropout recovery #2829, aggregate commitments #2830, fixed-point
encoding #3689) is outside protocol v1, and no claim on this page relies on
it. Its dropout recovery implements Shamir secret sharing in the repository
rather than taking it from an approved library, which is custom cryptographic
code under the rule above. It stays experimental and unlisted by any profile
until the independent review below accepts it and a new protocol version
catalogues it.

## Key lifecycle

1. **Generation.** Each site generates an Ed25519 signing key and an X25519
   agreement key locally with `cryptography`. OpenMed never bundles,
   transmits, or stores private keys; seeds leave the key object only through
   an explicit export to the operator's own key custody.
2. **Enrollment.** The site sends only its public keys, in a request signed
   by the new key and bound to its capability envelope and protocol profile
   digests. An operator-controlled authority records it in an append-only,
   hash-chained ledger (`openmed.training.federated.identity`, see
   [Federated site lifecycle](../training/federated-site-lifecycle.md)).
3. **Use.** The key signs per-round credentials for ephemeral round keys, and
   round keys sign envelopes that carry payload digests. Signed artifact
   transfer signs digests of round-bound records, never raw content (#2837).
4. **Rotation.** The site signs a rotation request with the old and the new
   key. Once it is recorded, anything signed under the old key is rejected,
   and no key can ever be enrolled again.
5. **Revocation.** A suspected compromise revokes the enrollment immediately.
   Each receiver rejects the participant's next message once the revocation
   record reaches its ledger copy.

Keys, key material, and signatures never appear in logs, errors, manifests,
or reports, which carry key identifiers and digests only.

## Transcript and evidence format

Private-learning records are canonical JSON (sorted keys, compact separators,
no floating-point special values), hashed with a domain-separated SHA-256 and
written as `sha256:<hex>`. A round manifest references the protocol profile by
digest (#2822). Signed transfer signs those digests (#2837). Evidence carries
controlled codes, counts, bands, and digests, and never raw values, site
names, paths, or endpoints.

## Independent review requirements

The model counts as reviewed only when all of these hold:

- The reviewer is independent of the authors of the reviewed code and has
  privacy and applied-cryptography expertise.
- The review covers this page, the `v1` protocol profile, the implementations
  of each allowed mechanism, and the evidence format.
- Each finding is recorded against a threat identifier and is either fixed or
  accepted with a written rationale.
- The review result is linked from the private-learning release notes.

Until then, private learning stays experimental (see
[Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis)),
and every "External review gate" in the register is an open item.

## Deterministic synthetic tests

`tests/unit/training/federated/test_protocol_profile.py` covers the profile
side of the register with synthetic inputs only:

- **Downgrade:** older and newer protocol versions, an unknown schema version,
  a profile missing a required mechanism, and Gaussian noise without clipping
  are all rejected. A narrower profile fails verification against the default
  digest.
- **Replay and tampering:** an edited payload or a malformed reference fails
  digest verification.
- **Metadata leakage:** synthetic forbidden-field markers in unknown fields
  and values are rejected, and no error message contains them.
- **Custom cryptography:** an experimental-package module that imports an
  unapproved cryptography library is reported by name.

The same test checks that this register lists exactly the `FederatedThreat`
identifiers, that each row names known assumptions, and that each evidence
cell points at an existing test or at the external review gate.
