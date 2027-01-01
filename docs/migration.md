# Migration guides

For the current release candidate, see [OpenMed 3.2 to 3.3](migration/3.2-to-3.3.md) for multimodal intake, local providers, wire versions and review controls.
The [3.1 to 3.2 guide](migration/3.1-to-3.2.md) covers the Python 3.11 minimum, synthetic rendering, multilingual privacy and local decision backends.
For the earlier governed-workflow migration, see
[OpenMed 3.0 to 3.1](migration/3.0-to-3.1.md): direct FHIR/OpenMRS and OMOP
writers, permission contracts, staged changes and reviewed execution.
The [2.5 to 3.0 guide](migration/2.5-to-3.0.md) covers the Journey migration.
The v1-to-v2 contract below remains available for older installations.

OpenMed v2 begins with the `2.0.0` release. This page is the durable upgrade
contract for applications moving from the final v1 line to v2. Update it
alongside the
[changelog](https://github.com/maziyarpanahi/openmed/blob/master/CHANGELOG.md)
whenever a v2 change affects downstream code. For the concrete first-major
upgrade checklist, see [Migrating from 1.9 to 2.0](migration/1.9-to-2.0.md).

## Compatibility contract

The v2 migration is not a package re-home. Documented imports from the
top-level `openmed` module remain available unless they complete the project's
deprecation process. Existing code such as the following should continue to
work:

```python
from openmed import OpenMedConfig, analyze_text, deidentify, extract_pii
```

New capability areas use explicit package imports instead of expanding the
root namespace indefinitely. These additions do not require existing v1 code
to change.

OpenMed follows [Semantic Versioning](release/semver-and-channels.md). Public
APIs receive at least one full minor-version warning window, emit a
`DeprecationWarning`, name their replacement, and appear under `Deprecated` in
the changelog. Breaking removal must wait for a major release; the warning
window does not permit a breaking change in a later minor release. See the
[public API deprecation policy](compliance/api-deprecation-policy.md).

## Upgrade checklist

1. Upgrade to the latest v1 release and run the application test suite before
   upgrading to v2.
2. Review the
   [changelog](https://github.com/maziyarpanahi/openmed/blob/master/CHANGELOG.md)
   from the installed version through the target v2 version.
3. Run tests with Python warnings enabled and replace any deprecated calls.
4. Keep established `from openmed import ...` imports unless a release note
   explicitly documents a completed deprecation.
5. Update type annotations that assume `analyze_text(...,
   output_format="dict")` returns a plain `dict`.
6. Re-run configuration, privacy, direct-identifier recall, and leakage tests
   with synthetic fixtures before deployment.

## Additive package surface

The following namespaces were added during v1 and remain available for v2.
They are imported explicitly and do not replace the stable root API.

| Namespace | Available since | Purpose | Upgrade action |
|---|---:|---|---|
| `openmed.structured` | 1.6.0 | Structured-data privacy namespace with public flowsheet and lab-panel structures in v2. | Existing v1 code is unaffected; adopt new public helpers only when the target release documents them. |
| `openmed.risk` | 1.6.0 | Re-identification risk reports, privacy budgets, k-anonymity, and audit diffs. | Import risk helpers from `openmed.risk`. |
| `openmed.interop` | 1.6.0 | Lazy optional adapters for FHIR, HL7 v2, dataframes, orchestration tools, and third-party libraries. | Use `available_adapters()` and install the adapter's optional extra. |
| `openmed.clinical` | 1.6.0 | Clinical context, relations, timelines, normalization, and extraction helpers. | Import clinical helpers from `openmed.clinical`. |
| `openmed.eval` | 1.6.0 | Evaluation suites, calibration, leakage, fairness, and release-gate evidence. | Import evaluation helpers from `openmed.eval`. |

## Changed and expanded surfaces

### Typed analysis results

Since 1.7.0, `analyze_text(..., output_format="dict")` returns an immutable
`AnalyzeResult` rather than a plain dictionary. Mapping access and `to_dict()`
preserve the v1 payload shape, so most callers can migrate incrementally:

```python
from openmed import AnalyzeResult, analyze_text

result: AnalyzeResult = analyze_text("Synthetic clinical text")
entities = result["entities"]       # legacy mapping access
payload = result.to_dict()          # explicit plain-dict boundary
```

See [Analyze Text Helper](analyze-text.md) for the current return contract.

### Policy-aware de-identification

The optional `policy=` argument has been available since 1.6.0. Prefer named
policy profiles over application-side combinations of redaction flags so that
arbitration and mandatory safety-sweep behavior stay versioned together:

```python
from openmed import deidentify

result = deidentify(text, policy="hipaa_safe_harbor")
```

See [De-identification API](api/deidentification.md) and [Configuration
Profiles](profiles.md).

### Async and streaming helpers

Async APIs are additive; synchronous v1 entry points remain supported.

- `openmed.interop.fhir.bulk.deidentify_ndjson_async` is available since
  1.8.0 for FHIR Bulk NDJSON workflows.
- `openmed.processing.advanced_ner.stream_token_classifier` is available since
  1.8.0 for asynchronous token-classification streams.
- Service async jobs and webhooks are documented in [Async REST Jobs &
  Webhooks](serving/async-jobs.md).

### Configuration validation

Keep validation at process boundaries. `OpenMedConfig`, `validate_input`, and
`validate_model_name` remain available from the root module. Review
[Configuration & Validation](configuration.md) when moving to a new major
version, especially for offline mode, model paths, devices, and optional
accelerated attention backends.

## Deprecations and compatibility aliases

| v1 surface | Status in 1.9.1 | Replacement | v2 action |
|---|---|---|---|
| `deidentify(..., shift_dates=True)` | Deprecated alias, still accepted | `deidentify(..., method="shift_dates")` | Use the method argument before 5.0; [removed in 5.0](migration/4.3-to-5.0.md#date-shift-boolean-alias). |

The following compatibility behaviors are not currently deprecated:

- `AnalyzeResult` mapping access and `to_dict()` preserve the legacy result
  payload.
- REST `GET /health` remains an alias for deployments that have not moved to
  `/livez` and `/readyz`.

If a later v2 release adds or removes a deprecation, the changelog is the
authoritative record and this table must be updated in the same change.

## Verify an upgrade

```bash
uv sync --extra dev --extra docs
uv run pytest tests/ -q
uv run mkdocs build --strict
```

For privacy-sensitive deployments, also run the applicable direct-identifier
recall, critical-leakage, span-integrity, and policy-profile gates before
promoting the new version.

## References

- [Changelog](https://github.com/maziyarpanahi/openmed/blob/master/CHANGELOG.md)
- [Release Streams, SemVer, and Channels](release/semver-and-channels.md)
- [Migrating from 1.9 to 2.0](migration/1.9-to-2.0.md)
- [Migrating from 2.0 to 2.1](migration/2.0-to-2.1.md)
- [Migrating from 2.1 to 2.2](migration/2.1-to-2.2.md)
- [Migrating from 2.2 to 2.3](migration/2.2-to-2.3.md)
- [Migrate from 2.3 to 2.5](migration/2.3-to-2.5.md)
- [Migrating from 2.5 to 3.0](migration/2.5-to-3.0.md)
- [OpenMed 2.5.0 Release Notes](release/v2.5.0.md)
- [OpenMed 2.3.0 Release Notes](release/v2.3.0.md)
- [OpenMed 2.2.0 Release Notes](release/v2.2.0.md)
- [OpenMed 2.1.0 Release Notes](release/v2.1.0.md)
- [OpenMed 2.0.0 Release Notes](release/v2.0.0.md)
- [OpenMed 1.9.1 Release Notes](release/v1.9.1.md)
- [OpenMed 1.9.0 Release Notes](release/v1.9.0.md)
- [Configuration & Validation](configuration.md)

## Planned 5.0 changes

The [4.x to 5.0 migration guide](migration/4.3-to-5.0.md) has one section per
5.0 break, with before and after examples and the matching `openmed migrate`
rule or codemod.

The [removals ledger](migration/5.0-removals.json) tracks the warning status and
replacement for each planned change. Run

The [planned 5.0 removals](migration/5.0-removals.md) table lists the warning
status and replacement for each planned change. It is rendered from the
[removals ledger](migration/5.0-removals.json). Run
`python scripts/release/check_removals_ledger.py` from the repository root to
check the entries against source, and
`python scripts/release/render_removals_ledger.py` to update the table after
changing the ledger.

### Typed span evidence

Free-form `OpenMedSpan.evidence` keys are deprecated in 4.3 and removed in
5.0, where `evidence` is a list of `EvidenceRef` locators and detector details
live in `metadata["detection"]`. Pass `evidence=[EvidenceRef, ...]`;
`OpenMedSpan.evidence_refs` keeps working. See the
[4.3 migration entry](migration/4.2-to-4.3.md#free-form-span-evidence) and the
[5.0 migration entry](migration/4.3-to-5.0.md#typed-span-evidence).

### Audit chain

Direct construction of `HashChainAuditLog` is deprecated in 4.3 and removed
in 5.0, where `CoreAuditSink` records each compliance event as a value-free
entry of the core chain (see [Audit chain](migration/4.3-to-5.0.md#audit-chain)).
Pass `CoreAuditSink(chain)` from `openmed.compliance` to
`assemble_dsar_package(..., audit_sink=sink)` or `Part11AuditEmitter(audit_sink=sink)`,
where `chain` is an `openmed.core.audit_chain.AuditChain`. The core ledger
holds only commitments. In 5.0 Part 11 records are `part11.audit` events on
that chain and exports are version 2; a 4.x version 1 Part 11 export is
re-anchored with `openmed migrate audit-chain` (see
[Part 11 and DSAR](migration/4.3-to-5.0.md#audit-chain-part11-dsar)).
Persist the core chain separately with `chain.write(path)` for independent
verification with `openmed audit verify-chain`.

### Policy receipts

In 5.0, every successful `POST /pii/deidentify` and `POST /v1/decisions`
response carries a `receipt` member holding a
[policy receipt](api/policy-receipts.md#policyreceipt). In 4.3, opt in early
with either of:

- the request header `Prefer: return=receipt` (RFC 7240); the response then
  sends `Preference-Applied: return=receipt`;
- the query flag `include_receipt=true`.

An opted-in response keeps every 4.x member and adds `receipt`. A response
that did not opt in keeps its 4.x body unchanged and sends a `Deprecation`
header with a `Link` to this entry; the date records the November 7, 2026
public migration announcement. Both shapes send `Vary: Prefer`, and both are
documented in the [OpenAPI contract](api/openapi.json).

Receipts are value-free. A de-identification receipt records the method, the
entity count in total and by canonical label, the policy when the request named
one, and whether a mapping was returned. A decision receipt records the result
state and reason codes, mode, backend kind, schema version, the access and
review flags and the number of options. Neither carries text, replacements,
identifiers or scores.

To make receipts verifiable, give the service a receipt signing key, kept
apart from webhook keys: `OPENMED_SERVICE_RECEIPT_SIGNING_SECRET` (or its
`_FILE` form, with an optional `OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID`), or a
rotating keyring file in `OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE`. An
embedding application can pass `create_app(receipt_signing_keyring=...)`
instead. Signed de-identification receipts also hold keyed `input_text` and
`output_text` digests, which a key holder recomputes with
`openmed.service.receipts.receipt_content_digest` to tie a receipt to one
request and response. Verify a receipt offline:

```python
from openmed.core.schemas import verify_policy_receipt

result = verify_policy_receipt(response.json()["receipt"], key)
assert result.valid
```

Without a key, receipts are unsigned (`"signature": null`) and carry no
digests, so verification reports `receipt_unsigned`. Treat an unsigned or
missing receipt as absence of policy evidence.

!!! note "5.0"
    `POST /pii/deidentify` now returns the receipt by default and the
    de-identification stream ends with a `receipt` line; the opt-in is
    accepted as a no-op. See
    [REST de-identification responses](migration/4.3-to-5.0.md#rest-deidentification-receipts).

### Generated clients

The hand-written TypeScript and Go REST clients are deprecated in 4.3 and
scheduled for replacement in 5.0. Existing 4.x calls keep their signatures.
Use the OpenAPI document for the service version you deploy when generating
client types and operations. Map each call by HTTP method and path. Preserve
your base URL, authentication, timeout and retry settings, and check streaming
and error handling against your service before switching traffic.
[OpenAPI contract](api/openapi.json)

### Service settings

In 4.3, run `openmed config service-check` against the service environment
before upgrading. An empty findings array exits zero. Each incompatible name or
value produces a setting name and a reason code and exits one. Startup also
logs these findings. The check uses the bundled schema for names, formats and
bounds and never opens configured files. The six legacy request-limit, logging
and tracing environment helpers are deprecated for 5.0. Read the declared
contract with `openmed.core.settings_registry.setting_declarations("service")`.

### MCP authorization parameter

Pass `authorization_config=` to `create_mcp_server`. The `auth_config=` alias
warns in 4.3, configures authorization exactly as before, and is scheduled for
removal in 5.0.
[Python authorization configuration](mcp-clients.md#python-authorization-configuration)

OpenMed 5.0 removes the alias; see
[MCP authorization alias](migration/4.3-to-5.0.md#mcp-auth-config-alias) in
the 5.0 guide.

### Android model acquisition

The Android MLX-named cache state and four model-store helpers emit compiler
warnings in 4.x and are scheduled for removal in 5.0. Select the artifact
format and runtime in an `ArtifactRef` and pass a cache directory explicitly.
Use `acquireArtifact` for acquisition, `cachedArtifact` for lookup, and
`artifactCacheState` for readiness.
[Android method migration table](android-integration.md#migrating-from-the-mlx-named-store)

### MCP non-loopback HTTP binds

The PHI-capable MCP server warns on non-loopback HTTP startup in 4.3.
For 5.0 bind the server to loopback behind an authenticated reverse proxy,
or use stdio. Docker deployments can colocate the proxy and the MCP server
in the same network namespace. A separate PHI-free server for code lookups
is planned for 5.0 and is not part of 4.3. 5.0 refuses the bind; see
[Local-only MCP server](migration/4.3-to-5.0.md#mcp-local-only).
[Transport and container examples](mcp-clients.md#streamable-http-connections)

### FHIR Bulk import path

Change the import module from `openmed.interop.fhir_bulk` to
`openmed.interop.fhir.bulk` and keep the same exported names. Importing the
legacy module warns in 4.3 and is scheduled for removal in 5.0.

```python
from openmed.interop.fhir.bulk import deidentify_ndjson
```

OpenMed 5.0 removes the legacy module; see
[FHIR Bulk import path](migration/4.3-to-5.0.md#fhir-bulk-import-path) in the
5.0 guide.

### Secret redaction in `openmed redact`

In 5.0, `openmed redact` (and `redact-files`) also redacts secrets such as API
keys, access tokens, authorization header values, and private-key blocks by
default, and the PHI-free report adds `secret_counts`, `detectors`, and a
`source` field on each offset. Pass `--only pii` or `--no-secrets` to keep the
4.x PII-only output. `--only secrets` redacts secrets without loading a model.

```bash
# 4.x output: PII only
openmed redact in.txt out.txt --only pii
```

[File redaction secrets](guides/file-redaction.md#secrets)


### Date shift boolean alias

| Before 4.3 | Preferred form |
| --- | --- |
| `deidentify(text, shift_dates=True)` | `deidentify(text, method="shift_dates")` |

The boolean remains supported through 4.x. Python warns at the call site of
every public API that accepts it: `deidentify`, `adeidentify`, `Pipeline.run`,
`StreamingDeidentifier`, `DocumentStreamDeidentifier`, `PrivacyGatewayConfig`,
the REST client's `OpenMedClient.deidentify` and `PIIDeidentifyRequest`, the
GraphQL `DeidentifyInput` and the `openmed_deidentify` MCP tool. When one of
these forwards your argument to another, you see one warning, not one per
layer. The data classes warn only when the field is set to a value.

REST exposes the fixed notice in the `OpenMed-Deprecation` response header,
and the OpenAPI document marks every `shift_dates` request field
`deprecated`. MCP returns it in `metadata.deprecation_notice`. Use the existing
method argument alone to select date shifting.

`OpenMed-Deprecation` appears only when a request sends `shift_dates`. It is
separate from the RFC 9745 `Deprecation` and `Link` headers that 4.3 sent on
`/pii/deidentify` responses for the receipt-free representation (see
[Policy receipts](#policy-receipts)). RFC 9745 marks a
whole resource as deprecated, so a request field that is deprecated uses the
OpenMed header instead.

OpenMed 5.0 removes the boolean from every surface; see
[Date shift boolean alias](migration/4.3-to-5.0.md#date-shift-boolean-alias)
in the 5.0 guide.
