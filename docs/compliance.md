# Compliance Posture

OpenMed provides evidence for local validation: audit reports, leakage metrics,
residual-risk scores, reproducible benchmark runs, and policy-profile outputs.
OpenMed does not self-certify compliance. Users validate against their own data,
jurisdiction, deployment controls, and counsel.

No de-identification tool can guarantee compliance or zero residual risk. Validate locally before any production or clinical use.

If you find a case where identifiers leak — a redaction bypass — treat it as a
security issue and report it **privately** through the
[Security & Disclosure policy](security/disclosure-policy.md), never as a public
issue, and without including real patient data.

## Framework Split

| Framework | What OpenMed supplies | What the user still owns |
|---|---|---|
| **HIPAA Safe Harbor** (`policy="hipaa_safe_harbor"`) | Profile mapping `CANONICAL_LABELS` to the 18 identifier classes, many-to-one; per-class leakage metrics; audit trail. | Confirming all 18 classes for their data; the "no actual knowledge" judgment. |
| **HIPAA Expert Determination** (`policy="hipaa_expert_review_assist"`) | Advisory quasi-identifier discovery, patient-level k/l/t measurement and transformation, materialized-output validation, reproducible leakage and residual-risk results, and aggregate expert-review evidence. | Selecting a qualified expert; reviewing population, auxiliary data, release context, composition, methods, thresholds, and utility; documenting and signing the determination. |
| **GDPR pseudonymization** (`policy="gdpr_pseudonymization"`) | Reversible `replace` with separable key mapping; deterministic surrogates; transform audit. | Key custody, re-id governance, lawful basis, DPIA. |
| **EU AI Act high-risk** | Logging through audit reports, documentation through cards, human oversight through review bundles, robustness through harness and golden suites, and cybersecurity through signing, local-only execution, and no raw logging. | Conformity assessment, registration, and deployment obligations. |

## Evidence Links

- [Structured release risk and expert-review evidence](reidentification-risk.md)
  documents advisory quasi-identifier discovery, complete patient-level k/l/t
  assessment, generalization and suppression, materialized-output validation,
  and aggregate-only evidence for qualified expert review.
- [Audit reports](https://github.com/maziyarpanahi/openmed/blob/master/openmed/core/audit.py)
  provide deterministic span provenance, residual-risk snapshots, manifest
  hashes, and optional signatures for de-identification runs.
- [Leakage metrics](./eval-harness.md#metric-bundle) are emitted in
  `BenchmarkReport` output for reproducible benchmark runs.
- [Residual re-identification risk](https://github.com/maziyarpanahi/openmed/blob/master/openmed/risk/reid.py)
  reports leakage and auxiliary linkage risk for text or table records.
- [Policy profiles](https://github.com/maziyarpanahi/openmed/tree/master/openmed/core/policies)
  capture the canonical policy literals and default action posture used by the
  runtime.
- [Pan-African Malabo Convention baseline](compliance/africa-malabo-baseline.md)
  maps Article 14(1) sensitive-data categories to conservative, non-`keep`
  canonical-label actions while preserving national-law precedence.
- [Privacy waiver lifecycle ledger](compliance/waiver-ledger.md) records
  deterministic, aggregate-only waiver state without identities or finding text.
- [Structured privacy access-review expiry gate](compliance/access-review-expiry.md)
  provides a deterministic, local-only check for review validity, policy
  fingerprint, and required decision categories.
- [Privacy report cardinality budgets](compliance/report-cardinality.md)
  bound typed report containers and emit only safe paths and counts when a
  report exceeds its local budget.

## Deployment Templates

These artifacts are templates requiring legal review, not legal advice. Adapt
them to the actual parties, purpose, data, jurisdiction, deployment boundaries,
and supervisory-authority guidance:

- [Breach-report template](compliance/templates/breach-report-template.md)
  organizes reviewed facts and evidence for suspected personal-data incidents.
- [Operator safety notice template](compliance/templates/operator-safety-notice.md)
  communicates affected releases, immediate actions, and verification steps
  after human approval.
- [Data Protection Impact Assessment template](compliance/dpia-template.md)
  connects a deployment's processing description, policy profile, audit
  residual-risk score, validation evidence, safeguards, and approval decision.
- [EHDS secondary-use evidence map](compliance/eu-ehds-secondary-use.md)
  maps OpenMed artifacts to European Health Data Space Regulation concepts for
  data holders preparing pseudonymised or anonymised data, and lists what
  OpenMed does not do.
- [Data Processing Agreement template](compliance/dpa-template.md) covers the
  local/on-device baseline, no-telemetry posture, sub-processor inventory, data
  return or deletion, and reversible-pseudonymization key custody.
- [EU AI Act and GDPR model-card field specification](compliance/model-card-eu-ai-act-fields.md)
  defines intended-purpose, limitation, accuracy/leakage, human-oversight,
  robustness, and GDPR fields for manifest- and `BenchmarkReport`-backed cards.
- [AI Act technical-documentation evidence map](compliance/eu-ai-act-technical-documentation.md)
  maps every Annex IV section to the OpenMed artifact that can support it and
  names the sections that remain entirely the provider's own.

## Regional implementation checklists

These operational checklists help teams prepare jurisdiction-specific review;
they do not replace legal advice or supervisory-authority guidance:

- [GDPR data-subject access and deletion export](compliance/gdpr-dsar-export.md)
  covers local evidence collection, identity verification, export, deletion,
  and audit handling.
- [EU pseudonymisation and anonymisation terms](compliance/eu-pseudonymisation-terms.md)
  maps each OpenMed action to its default GDPR category and to the evidence an
  anonymisation claim would need, citing the EDPB pseudonymisation guidelines
  and Court of Justice case law.
- [Kenya Data Protection Act identifier checklist](compliance/ke-dpa-identifier-checklist.md)
  maps synthetic identifier fixtures and conservative validation steps.
- [Nigeria Data Protection Act identifier checklist](compliance/ng-ndpa-identifier-checklist.md)
  documents local identifier handling and deployment review.
- [South Africa POPIA identifier checklist](compliance/za-popia-identifier-checklist.md)
  documents synthetic validation and residual-risk review.

## Policy Literals

Use these exact literals in docs, examples, and deployment configuration:

| Literal | Posture | Default action bias | Arbitration mode |
|---|---|---|---|
| `hipaa_safe_harbor` | Redact all 18 HIPAA identifiers, no exceptions. | `remove`/`mask` | High-recall union; safety sweep mandatory; residual-risk ~0. |
| `hipaa_safe_harbor_clinical` | Mask the listed Safe Harbor identifier classes and every unrecognized label; keep recognized clinical concepts, demographics and roles. Not an attestation profile; see the disclosure boundary below. | `mask` identifiers and unknown labels, `keep` recognized clinical labels | Balanced; safety sweep mandatory; output needs review before disclosure. |
| `hipaa_expert_review_assist` | Flag + surrogate, leave clinical content; produce expert-review audit. | `replace` surrogates | Balanced, with reviewer escalation on low confidence. |
| `gdpr_pseudonymization` | Reversible pseudonyms, mapping retained under key. | `replace` + `reversible_id` | Balanced; `keep_mapping=True`; HMAC reversible IDs. |
| `africa_malabo_baseline` | Conservative Article 14(1) sensitive-data baseline; national law prevails where stricter. | `mask` | High-recall union; safety sweep mandatory; no replacement mapping. |
| `india_health_id` | Fully redact ABHA, ABHA Address, context-confirmed UPI, and ration-card identifiers in clinical records. | `mask` | High-recall union; safety sweep mandatory; raw identifier logging forbidden. |

### `hipaa_safe_harbor_clinical` disclosure boundary

`hipaa_safe_harbor_clinical` keeps a note readable while it masks the listed
Safe Harbor identifier classes. It is not a second Safe Harbor profile, and
OpenMed does not treat its output as Safe Harbor de-identified data.

- **Masked:** names, contact details, record and account numbers, device and
  vehicle identifiers, URLs, IP addresses, dates, times, ages, geography and
  organization names.
- **Masked by default:** every label OpenMed does not recognize. An unknown
  label normalizes to `OTHER`, and this profile masks `OTHER`.
- **Kept:** recognized clinical concepts, gender, ethnicity, eye color, height,
  occupation, job title, job department, card issuer, amounts and currency.
  `hipaa_safe_harbor` masks all of these, and `LABEL_TO_HIPAA` assigns most of
  them to the class "any other unique identifying number, characteristic, or
  code".

Use the output for review, abstraction and quality work inside the access
boundary that already covers the source records. Before any disclosure outside
that boundary, run `hipaa_safe_harbor`, or have a qualified reviewer assess the
kept content under the Safe Harbor "no actual knowledge" condition or by Expert
Determination. A rare diagnosis, occupation or demographic combination can
identify a person even when every listed identifier is masked.

The [HIPAA Safe Harbor attestation](compliance/hipaa-safe-harbor-attestation.md)
accepts only `hipaa_safe_harbor` audit reports. It rejects a report produced
with `hipaa_safe_harbor_clinical`.
