# Changelog

All notable changes to OpenMed will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [5.0.0] - 2027-01-01

OpenMed 5.0 adds policy receipts to de-identification, decisions and proxy
responses. It unifies audit events and removes the aliases deprecated in 4.3.
Before upgrading, read the [4.x to 5.0 migration guide](docs/migration/4.3-to-5.0.md).
Run `openmed migrate code PATH` to preview Python changes and
`openmed migrate records PATH --dry-run` to check stored records.
The [4.3 LTS line](docs/release/lts-backport-policy.md) remains available
for deployments that need more time to validate the upgrade.

### Added

- Derive the DICOM date-shift key from PatientID and a caller-supplied secret
  with `derive_patient_key`, and accept an integer `seed`, in
  `DicomHeaderDeidPolicy` (#6004).
- `openmed migrate code PATH... [--write]` rewrites the three Python aliases
  removed in 5.0 in your own source: `shift_dates=True` becomes
  `method="shift_dates"`, imports of the FHIR Bulk compatibility module point
  at `openmed.interop.fhir.bulk`, and `create_mcp_server`'s `auth_config`
  keyword becomes `authorization_config`. It uses only `ast` and `tokenize`,
  keeps comments and formatting outside the rewritten tokens, prints a unified
  diff unless `--write` replaces files atomically, and reports sites it cannot
  rewrite without guessing, such as `shift_dates` passed from a variable,
  with their file, line, column and a finding code (#5181).
- `scripts/release/check_scheduled_removals.py` fails a 5.x release candidate
  while an API scheduled for removal still ships: a removals-ledger entry not
  yet marked `removed`, a `removed` entry whose symbol or deprecation marker is
  still in the tree, or a Python, Kotlin, Swift, TypeScript or Go deprecation
  marker whose removal release has arrived. Its value-free JSON report lists
  codes, symbols and `file:line` locations only. The SDK release-candidate and
  release-gates workflows run it, and `openmed.eval.release_readiness` requires
  a clean report from 5.0.0 on, so 4.3 patch candidates are unaffected (#5117).
- The gRPC `Deidentify` and `StreamDeidentify` RPCs return a value-free
  `PolicyReceipt` message, a new `openmed.proto` message that mirrors the
  receipt JSON envelope: `DeidentifyResponse.receipt` on every response and
  `DeidentifyStreamResponse.receipt` on the final stream message only. It
  matches the REST receipt for the same input and is signed with the same
  receipt key settings; `create_grpc_server` and `OpenMedGrpcServicer` accept
  `receipt_signing_keyring`, and `policy_receipt_to_dict` converts the message
  back for `verify_policy_receipt`. A configured key that cannot be read fails
  both RPCs with `INTERNAL` before any model work (#5165).
- `openmed migrate` converts stored 4.x spans with the lossless `span 1 -> 2`
  rule (`openmed.core.schemas.span.migrate_span_v1`): evidence keys move to
  `metadata["detection"]`, `evidence` becomes an `EvidenceRef` list led by the
  span's own text locator, and unknown evidence keys are reported by name and
  count only. `openmed migrate check` and `openmed migrate records` gain
  `--write`, which replaces fully losslessly migratable files atomically;
  both commands stay dry runs by default, and `records` no longer requires
  `--dry-run` (#5161).
- Keep privacy-proxy placeholders stable across the turns of a chat: with
  `[conversation_vault]` enabled, requests that send
  `x-openmed-conversation-id` get one placeholder per identifier for the life
  of the conversation, and placeholders from earlier turns are restored while
  other conversations' stay rejected. Values stay sealed with the
  `EncryptedMappingVault` scheme, conversations expire after an idle TTL or on
  `DELETE /v1/openmed/conversations/{id}`, and the optional file store needs
  an operator key and holds no plaintext (#5125).
- Run the privacy proxy from a container: `Dockerfile.proxy` builds a
  Torch-free image on a digest-pinned slim Python base with ONNX Runtime,
  runs as the non-root UID 65532 with `openmed proxy serve` as its entrypoint
  and a `/health` healthcheck. The docs show a one-command `docker run` that
  binds the host port to `127.0.0.1` with a read-only root filesystem, and
  the multi-arch container workflow builds and smoke-tests the image without
  pushing it (#5173).
- Run the privacy proxy without writing code: `openmed proxy check --config`
  validates the file, builds the app without a socket and prints the
  value-free effective configuration (exit 1 with findings when refused), and
  `openmed proxy serve --config` serves it with Uvicorn on `127.0.0.1:8787`
  by default. A non-loopback listener is refused before binding unless
  authentication is enabled (#5129).
- `docs/service/privacy-proxy.md` now opens with a quick start around
  `openmed proxy serve` for both OpenAI-shaped and Messages-shaped clients:
  base-URL settings, synthetic requests for each shape, the request
  lifecycle, a feature guide covering streaming, tool calls, refused content,
  placeholder scope, evidence, limits and errors, and a plain statement that
  the proxy is a privacy boundary, not a compliance certification (#5132).
- `openmed.service.privacy_proxy` forwards signed Messages `thinking` and
  `redacted_thinking` blocks on assistant turns byte-identical, refuses a
  client-supplied thinking text that trips the outbound tripwire with
  `thinking_block_contains_identifier`, and passes streamed `thinking_delta`
  and `signature_delta` events through unchanged. The chat route gains a
  `reasoning_fields` option (`restore` by default, or `drop`) for unsigned
  `reasoning_content` and `reasoning` fields, and forwards `reasoning_effort`
  unredacted (#5169).
- `openmed.service.privacy_proxy` streams `POST /v1/messages` responses with
  `"stream": true` as named Messages server-sent events. Placeholders split
  across `text_delta` events are held back per content block, `tool_use`
  input fragments are restored after reassembly, plain-text transports get a
  synthesized message, and failures end the stream with one value-free
  `error` event (#5119).
- `server.json` manifests for both MCP servers in `openmed/mcp/manifests/`,
  written by `scripts/generate_mcp_manifests.py` from the package version, the
  tool registries and the settings schema. `openmed-mcp` declares stdio only;
  `openmed-med-codes` declares stdio and Streamable HTTP. `--check` fails on a
  stale manifest, and `README.md` carries the `mcp-name:` markers registries
  use for PyPI ownership checks (#5151).
- `openmed-med-codes` refuses patient-like input before any lookup: codes
  must match their system's format (`invalid_code_format`), terms are capped
  at 120 characters and 12 words (`input_too_long`), and multi-line terms,
  long numbers and anything the deterministic safety sweep flags as an SSN,
  email, phone number, date, record number, card number, IP address or URL
  are refused with `phi_input_refused`. Refusals and log lines carry codes and
  argument names only (#5149).
- `openmed-med-codes`, a PHI-free MCP server in `openmed.mcp.med_codes`, looks
  up, validates and navigates codes with `lookup_code`, `validate_code`,
  `code_ancestors`, `code_children`, `crosswalk_code`, `search_terms` and
  `list_vocabularies`. Every tool is `phi_free`, read-only and closed-world.
  It loads code systems only from operator-supplied release files (ICD-10-CM,
  HPO, LOINC, RxNorm, MeSH, CVX) plus the bundled CC0 crosswalks, refuses
  SNOMED CT, CPT and UMLS, and serves stdio or Streamable HTTP (#5148).
- Add `openmed-mcp --list-tools`, which prints each registered tool's name,
  version, title and behavior hints without starting a server, and `--json`
  for machine-readable output; it works without the `mcp` package (#5186).
- `openmed[pii]` is the smallest de-identification install: ONNX Runtime,
  `tokenizers` and NumPy, without Torch or Transformers. With only that extra
  installed, `openmed.deidentify()` and `openmed redact` pick the ONNX backend
  automatically, the ONNX availability probe no longer requires
  `huggingface_hub`, and missing-runtime errors name `openmed[pii]` (#5157).
- `packaging/pii-model-en/` builds the `openmed-pii-model-en` companion wheel
  reproducibly with the standard library. Model files are read from a local
  snapshot, or fetched with `--fetch` from the Hugging Face revision pinned in
  `manifest.json`. Every file must match its committed size and sha256 before
  the wheel is written. The installed package exposes `model_dir()`,
  `manifest()` and `verify()` and ships LICENSE and NOTICE. The pinned
  ClinicalE5 INT8 model is marked `not_qualified`, and the wheel is not
  published or added to `openmed[pii]` (#5158).
- When the `openmed-pii-model-en` companion wheel is installed, the ONNX
  backend resolves the default English PII model to the bundled files. It
  verifies their sizes and sha256 digests and makes no network call, so a first
  `openmed.deidentify()` or `openmed redact` succeeds offline. Results record
  value-free `metadata["model_source"]` (`bundled`, `hub` or `local`).
  Tampered files raise `BundledModelIntegrityError`. Explicit model ids are
  unchanged, and without the companion the default fails fast with an install
  hint (#5159).
- `scripts/install/smoke_check.py --artifacts DIR --profile pii` installs the
  built wheel with `[pii]` and a synthetic companion model into a fresh venv.
  It then redacts a synthetic note through the installed `openmed redact` while a
  `sitecustomize` socket guard refuses and records every connection. The profile
  fails on any connection attempt, on any synthetic identifier left in the output,
  if Torch or Transformers resolves, or if the default model does not come from
  the bundled companion. The `sdk-compatibility` CI job runs it on Linux and
  macOS for pushes and for pull requests that touch packaging or the PII path
  (#5160).
- `docs/offline-redaction-quickstart.md` walks through the slim
  `openmed[pii]` install: secret redaction with no model, a one-time pinned
  model download, PII and secret redaction of a file, piped text through
  `/dev/stdin`, and a report-based exit status for scripts. It is linked from
  the persona quickstarts and the README quick start, and a test runs every
  documented command against synthetic samples with sockets and Torch
  blocked (#5180).
- Add the model router operator guide (`docs/service/model-router.md`): egress
  classes, the data-class matrix and the tripwire rule per surface, the
  deny-by-default rule, how the proxy, REST gateway and MCP surfaces find
  their route, transport and circuit breakers, fallback, four example tables
  (local only, local plus one redacted public provider, one table for every
  surface, and a shadow challenger with a route budget) that pass
  `openmed router check` in a test, route budgets, staging, promoting and
  rolling back tables with `openmed router stage`, `promote` and `rollback`,
  the offline-mode override and every denial reason code (#5177).
- `scripts/release/openapi_release_diff.py` compares `docs/api/openapi.json`
  with the newest `v4.3.*` tag and fails on removed paths, operations,
  parameters and response fields, newly required request fields, and narrowed
  request types or enumerations that lack an entry in
  `scripts/release/openapi_break_allowlist.json`, and on entries that match no
  break. Reports list each break's code, operation and JSON pointer without
  document values, and the SDK release-candidate workflow runs the diff,
  skipping with a notice until a 4.3 tag exists (#6002).
- Add `detectSecretTokens()` to the web package. It finds the provider tokens
  and private-key blocks that the Python secret detector recognizes and returns
  only their categories and UTF-16 offsets (#6099).
- Add a secret-token detector to OpenMedKit Swift:
  `OpenMedSecretTokenDetector.detect(in:)` ports the provider token shapes and
  the private-key block rule of `openmed.core.secrets`, and returns
  `OpenMedSecretTokenFinding` values that hold a category and Unicode scalar
  offsets, never the matched text (#6100).
- Document every local privacy-proxy reason code with its HTTP status,
  meaning and next step in `docs/service/privacy-proxy.md`, with an AST-based
  test that fails when a new code is left undocumented (#5183).
- Document every built-in MCP tool with its version and read-only,
  destructive, idempotent and open-world hints in `docs/mcp-tools.md`,
  generated from the tool registry and guarded by a drift test (#5187).
- Add opt-in Prometheus metrics to the local privacy proxy. With
  `OPENMED_PRIVACY_PROXY_METRICS_ENABLED=true`, `GET /metrics` exports
  `openmed_proxy_requests_total{api_shape,outcome,reason}` and
  `openmed_proxy_placeholders_total{direction}`. Every label value comes from
  a closed list, unknown reason codes are exported as `other`, and no label
  carries request ids, model names, hashes or text (#5130).
- Serve the privacy-proxy model list at `GET /v1/models`, returning the declared ids in the OpenAI list shape and the Anthropic Messages list shape when the request carries an `anthropic-version` header, with `OPENMED_PRIVACY_PROXY_MODELS` and no transport or model call (#5174).
- Detect passwords embedded in connection-string URLs as a `url_credential`
  category in the local secret detector, reporting only the password segment
  and skipping placeholders and runtime references (#5189).
- `openmed.service.privacy_proxy` answers non-streaming `POST /v1/messages`
  requests with a Messages `message` object. It restores the request's own
  placeholders in `text` blocks and `tool_use` inputs, wraps plain-text
  transport replies with a deterministic `msg_` id, and rejects unknown,
  duplicated or mangled placeholders with HTTP 502 (#5118).
- Describe the privacy proxy in a TOML configuration file validated by the
  registered `privacy_proxy_config.schema.json`:
  `openmed.service.privacy_proxy.settings.load_privacy_proxy_config` binds
  `127.0.0.1` by default, lets file values override the
  `OPENMED_PRIVACY_PROXY_*` settings through the same validators, accepts
  secrets only as file references, and reports every problem as a JSON
  pointer with a fixed code that never echoes the value (#5128).
- `scripts/release/qualify_bundled_pii_model.py` qualifies a small English PII
  model for the slim `openmed[pii]` install: it measures FP32 and INT8 ONNX
  bundle sizes against PyPI's per-file limit, checks licenses and training-data
  provenance against the committed candidate list, and scores direct-identifier
  recall, critical leakage and the per-label INT8 recall delta on synthetic
  fixtures with sockets blocked. `docs/release/pii-bundled-model.md` records the
  evidence: no candidate qualifies yet, and the ClinicalE5-Small-33M INT8
  artifact is the only one that fits a companion wheel. A tiny synthetic ONNX
  PII classifier in `tests/fixtures/onnx/tiny_pii` backs offline runtime
  tests (#5156).
- Add `openmed.redact`, which redacts PII and secrets in one call and returns
  one merged, value-free span set with label, offsets and source detector.
  A secret finding wins over an overlapping credential-labelled PII span,
  otherwise the longer span wins, and `pii=False` loads no model (#5154).
- Save the resolved Android SDK configuration as portable JSON and compare
  configurations by their six public values (#6114).
- Use `-` for standard input or output in `openmed redact-files`. Choose
  an explicit input format and use `--report` for a separate summary (#5191).
- `openmed.service.privacy_proxy` redacts tool traffic in Messages API
  requests: every string leaf of a `tool_use` input and the string or text
  block content of a `tool_result` are replaced before the transport is
  called, while `id`, `name`, `tool_use_id` and `is_error` are kept byte for
  byte. An image or other non-text block inside a tool result is refused with
  `content_block_unsupported` (#5122).
- `openmed.service.privacy_proxy.messages_upstream.MessagesUpstream` sends
  redacted Messages requests to a Messages API endpoint. Every call needs an
  egress-policy decision before the API key is read or the body is
  serialized; the key comes from a mounted secret file, the
  `anthropic-version` header is pinned in configuration, redirects are
  refused, and streamed responses are passed on event by event. Errors carry
  reason codes only (#5127).
- Detect GitLab, SendGrid and DigitalOcean tokens and Slack incoming-webhook
  URLs in the local secret detector (#6096).
- Use `--no-offsets` for counts-only redaction reports (#6115).
- Add `openmed.service.model_router` provider declarations: each `ProviderSpec` names an API shape, endpoint, credential-file reference and a required egress class (`local_only`, `loopback`, `private_network`, `public_internet`) that is checked against the endpoint without DNS, `ProviderRegistry` denies undeclared providers with `provider_not_declared`, and each provider projects onto a value-free capability entry and the egress-policy request (#5134).
- Add `openmed.service.model_router.routes`: a `RouteTable` maps a surface,
  task and model alias to an ordered provider list with a data-class
  requirement, and `RouteTable.resolve` returns a deterministic `RouteDecision`
  (allow or deny, reason code, route id, provider id, egress class, table
  digest). Resolution denies by default with `no_route`, `invalid_context` or
  `data_class_not_allowed`, never raises, and `RouteDecision.to_safe_dict()`
  carries no request text (#5135).
- Add the model-router data-class matrix in
  `openmed.service.model_router.policy`: raw text reaches only in-process
  `local_only` providers, or `loopback` providers on routes that set
  `allow_raw_text`; `private_network` and `public_internet` providers receive
  redacted text only with a passing tripwire (`RouteContext.tripwire_passed`).
  Route decisions deny with `raw_text_not_permitted` or `tripwire_not_passed`,
  and a table that would send raw text to a remote provider fails to load with
  `raw_text_to_remote_provider` (#5137).
- Define the model route-table file format as the registered JSON Schema
  `model_route_table.schema.json`, listed in `SCHEMA_NAMES`, the schema
  contract registry and both fingerprint snapshots. `RouteTable.from_file`,
  `RouteTable.from_toml` and `RouteTable.from_mapping` validate TOML or JSON
  tables against it, and every refusal names the offending field by JSON
  pointer (for example `missing_field` at `/providers/1/egress_class`) without
  its value (#5142).
- Add `openmed router check <file>`, which validates a route table offline
  and prints its providers (with endpoint digests, never URLs) and routes, or
  exits 1 with the reason code and JSON pointer, and `openmed router explain`,
  which prints the decision the router returns for one synthetic call. Both
  support `--json` (#5175).
- Enforce task allow-lists on model routes: tasks come from a closed
  vocabulary (`chat`, `summarize`, `extract`, `classify`, `deidentify`,
  `code_lookup`) in the route-table schema, every route must declare them,
  `request_task` reads the `x-openmed-task` header or the surface default,
  and an unknown or unlisted task is denied with `task_not_allowed` without
  being echoed (#5136).
- Never fail over to a provider with a broader egress class: when a route's
  primary provider has an open circuit in the service circuit breaker, the
  router picks the next available provider whose egress class is no broader
  and that passes the data-class matrix (`fallback_selected`, with the
  fallback reason and source on the decision), or denies with
  `no_eligible_fallback` (#5138).
- Deny every non-local model route in offline and local-only mode: when
  `OPENMED_OFFLINE` or `config.local_only` is on, only `local_only` and
  `loopback` providers are eligible, everything else is denied with
  `offline_mode` ahead of any allow rule, and `openmed router explain` shows
  the mode and gains `--offline` to preview it (#5145).
- Route privacy-proxy requests through the model router:
  `openmed.service.privacy_proxy.create_app` takes a `route_table` and
  per-provider `upstreams`, resolves each request's `model` to a
  `RouteDecision` on the `proxy` surface before any transport call, and
  refuses a denied request with `503 privacy_proxy_not_configured` and the
  router's reason code (for example `no_route`, `task_not_allowed`,
  `offline_mode`, `api_shape_unsupported` or `provider_transport_missing`).
  The task comes from the `x-openmed-task` header, the decision is resolved
  after the outbound tripwire passed, and `create_app(resilience=...)` runs
  upstream calls through a circuit breaker per provider so an open primary
  fails over without widening the egress class. An injected `transport` keeps
  working as the `local_only` provider `injected-transport`.
  `openmed.service.model_router.bindings` adds `RouteBinding`,
  `RoutedTransport.run` and the value-free `ModelRouteDenied` error that the
  other surfaces reuse (#5143).
- Route `POST /privacy-gateway/complete` through the model router: the
  endpoint resolves a `RouteDecision` on the `gateway` surface, with the task
  from the `x-openmed-task` header, before any transport call, taking the
  transport from `app.state.model_route_table` (with
  `app.state.model_route_transports`, sharing the runtime's circuit
  breakers), then an injected `app.state.privacy_gateway_transport` (the
  `local_only` provider `injected-transport`), then
  `OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT`, which becomes the single
  `public_internet` provider `legacy-privacy-gateway` whose route accepts
  only redacted text. A denied route, including `offline_mode`, returns
  `503 privacy_gateway_not_configured` with the router's reason code and
  makes no network call (#5144).
- Route the MCP clinical pipeline's external `ground` stage through the model
  router: `openmed_clinical_pipeline`, `build_mcp_tool_handlers` and
  `create_mcp_server` take `model_route_table` and `model_route_transports`,
  and the stage resolves a `RouteDecision` on the `mcp` surface with the
  `code_lookup` task before the privacy gateway calls anything; route-table
  providers share the service runtime's circuit breakers. Without a
  table, an injected privacy-gateway provider and then the legacy
  `OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT` translation apply. A denied stage
  fails the pipeline with `model_route_denied` (reason code, provider id and
  egress class only), keeps the artifacts of the stages that ran and makes no
  network call (#5176).
- Add shadow challengers to `openmed.service.model_router`: a route may name a
  `challenger` provider with a `sample_fraction` (default 0) in the route-table
  schema, the table refuses
  a challenger whose egress class is broader than the route's first provider,
  and `ShadowRunner` calls the challenger after the champion answers on sampled
  `redacted_text` or `value_free` calls (deterministic by request-id digest),
  discards its output and appends a value-free comparison of placeholder
  integrity, schema validity, refusal and reported usage to the audit sink
  (#5139).
- Add route-table versions to `openmed.service.model_router`:
  `RouteTableStore` stores each validated table as canonical JSON under its
  SHA-256 digest and routes through an atomically replaced pointer that keeps
  the `previous` and `last_known_good` digests; `openmed router stage`,
  `promote <digest>`, `rollback` and `status` drive it, an invalid or altered
  version is never activated, and each transition is appended to the audit
  sink (`--audit-chain` on the command line) before the pointer moves (#5140).
- Add per-route budgets to `openmed.service.model_router`: a route may carry a
  `budget` (part of the route-table schema) capping requests, redacted input
  characters and upstream-reported tokens per window, and `RouteBudgetLedger`
  keeps in-process counters on an injected clock, denies with `budget_exceeded`
  before the provider is called and emits value-free budget events (route id,
  dimension and counts) (#5141).
- Register decision-server backends as model-router providers: a route table
  declares a decision server with `"kind": "decision_server"` (the
  `system_one` or `openai_decisions` API shape, `loopback` or
  `private_network` only, `public_internet` refused),
  `load_decision_provider` derives its egress class from the backend's scope
  and refuses a mismatch, and `route_decision_backend` resolves a route
  decision before every call, so an unrouted call, or a redacted request that
  trips the safety sweep, returns `decision_route_denied` before any socket
  opens. The service and MCP decision surfaces route when a table is
  configured (#5178).
- `docs/migration/4.3-to-5.0.md` opens the 4.x to 5.0 migration guide with one
  section per planned break, and `scripts/release/check_migration_guide_coverage.py`
  fails when an `announced_breaks` entry, a REST break-allowlist entry or a
  removed ledger entry does not link to a section of it. The removals ledger
  accepts a `removed` status for entries that 5.0 deleted (#5099).
- The `decision_result` record migrator moves stored 4.x decision results to
  the receipted 2.0.0 result document with a
  `{"status": "not_recorded", "receipt_type": "decision"}` marker in place of
  the receipt and reports the step as lossy; `openmed migrate check` shows it.
  `openmed.core.schemas.policy_receipt.verify_policy_receipt` reports the
  marker as `receipt_not_recorded`, never as valid, and
  `not_recorded_receipt` and `is_not_recorded_receipt` build and recognize it
  (#5164).
- `openmed migrate audit-chain LEGACY --output NEW` re-anchors a verified 4.x
  compliance chain payload or version 1 Part 11 export on the unified audit
  chain: it refuses a broken legacy chain with the failing sequence number,
  writes a new chain whose first `audit_chain.anchor` event records the legacy
  format, entry count, head hash and file digest, and never modifies the
  legacy file. `openmed audit verify-chain NEW --legacy LEGACY` checks the
  anchor, and `verify-chain` verifies version 1 Part 11 exports read-only
  (#5163).
- Privacy-proxy and privacy-gateway receipts carry a signed route section
  (`route.provider_id`, `route.egress_class`, `route.reason_code`,
  `route.route_id`, `route.fallback_reason`, `route.fallback_from`,
  `route.table`, `route.decision_event` and `route.shadow`), and every
  model-router decision, including a denial, appends a value-free
  `model_route.decision` event to the unified audit chain: the proxy with
  `create_app(audit_sink=...)`, the REST gateway on its audit trail, and
  routed decision backends with `audit_sink=`. An allowed decision that
  cannot be recorded is refused with `route_audit_unavailable` before any
  egress. `model_route.decision`, the shadow comparison and the route-table
  transition events are registered audit-event allowlists (#5146).
- The local privacy proxy redacts embeddings requests at `POST /v1/embeddings`
  (and `/embeddings`). Each string input is redacted on its own and only the
  redacted text reaches the transport; token-array inputs are refused with
  `token_input_unsupported` and no upstream call. The transport's vectors are
  returned unchanged with a value-free `openmed_receipt` policy receipt, and
  `OpenAICompatibleUpstream` posts these requests to `/embeddings`. (#6013)
- The local privacy proxy accepts OpenAI Responses API requests at
  `POST /v1/responses` (and `/responses`). Text in `input`, `instructions`,
  function-call arguments and function-call outputs is redacted with the same
  placeholder map as the chat route. `tools`, `tool_choice` and `text` are
  forwarded unredacted and fail closed on identifiers. Restored responses
  carry a value-free `openmed_receipt` policy receipt built by the shared
  `openmed.service.privacy_proxy.receipts` helper. Image, audio and file
  parts, streaming, `previous_response_id`, `conversation`, `background` and
  stored prompts are refused with typed reason codes before any extractor or
  transport call. (#6006)
- `openmed.service.privacy_proxy.upstreams.OpenAICompatibleUpstream` sends
  privacy-proxy requests to a remote OpenAI-compatible provider. Each call
  needs an egress-policy decision before the credential is read or the
  redacted body is serialized (a denial returns HTTP 503 and opens no socket),
  reads the provider key from a mounted secret file instead of inbound
  headers, refuses redirects, applies connect and read timeouts, and reports
  failures with value-free reason codes and an endpoint digest only. The
  shared `EgressCheckedUpstream` base carries the same guarantees for other
  provider shapes. (#5126)
- The privacy proxy serves OpenAI-compatible Decisions calls at
  `POST /v1/decisions` and `/decisions`. The input, instructions, choice
  values and descriptions and level labels are redacted and tripwire-checked
  before anything is sent, questions and choices travel as `q{i}` and
  `option_{j}` ordinals, and only a route-table provider with the
  `openai_decisions` API shape (task `classify`) may serve the request,
  usually through the new `DecisionsUpstream`. Answers are validated against
  the screened request (an answer holding a placeholder is refused with
  `unexpected_placeholder`), each choice is recomputed from the returned
  probabilities, and the caller's names come back with a decision advisory
  and a signed receipt marked `remote_unqualified`, `review_required` and not
  an `autonomous_action`. The System One screening rules moved to the shared
  `openmed.service.decision_screening` helper, and the chat, Responses,
  embeddings and Decisions receipts now come from one
  `openmed.service.privacy_proxy.receipts` module. (#5193)
- The privacy-proxy no-egress proof covers Decisions traffic: the sentinel
  suite plants the synthetic corpus in the Decisions context document,
  question instructions, every choice value and description, every level
  label, the question names and inbound headers, and checks the bytes handed
  to an injected upstream and to `DecisionsUpstream` behind
  `httpx.MockTransport`. A test double that skips option-label redaction makes
  the suite fail at exactly those labels, and the release-gate row for the
  proof lists the chat-completions, Messages and Decisions shapes. (#6011)

### Changed

- **Breaking:** Refuse to retain modified DICOM dates without a patient key,
  fixed offset or seed. Each file previously got its own random shift, which
  silently scrambled the intervals between files of one patient. See the
  [migration guide](docs/migration/4.3-to-5.0.md#dicom-date-retention-needs-a-stable-shift) (#6004).
- The Go REST client parity test renders the client from
  `docs/api/openapi.json` in memory and diffs it against the committed
  `clients/go/client_gen.go` instead of matching hand-maintained regular
  expressions, and a new `go-rest-client` CI job checks the generated file,
  `gofmt`, `go vet ./...` and `go test ./...` with Go 1.22 on every pull
  request, so a hand edit or an unregenerated OpenAPI change fails with the file
  name (#5167).
- The Go REST client is generated from `docs/api/openapi.json` into
  `clients/go/client_gen.go` by the same script (`go generate ./...`), with one
  method per OpenAPI operation and one type per schema, and the hand-written
  `client.go` is removed. The module path is now
  `github.com/maziyarpanahi/openmed/clients/go/v5`, tagged in lockstep as
  `clients/go/vX.Y.Z`; `transport.go` keeps the base-URL policy, bounded reads,
  `*APIError` and a generic NDJSON `EventStream`, and renamed or removed 4.x
  calls are mapped by HTTP method and path in the 5.0 migration guide (#5113).
- The TypeScript REST client parity test renders the client from
  `docs/api/openapi.json` in memory and diffs it against the committed
  `src/rest.generated.ts` instead of matching hand-maintained regular
  expressions, and the `typescript-rest-client` CI job runs
  `npm run generate:check` before it builds, so a hand edit or an unregenerated
  OpenAPI change fails with the file name (#5166).
- `@openmed/rest-client` is generated from `docs/api/openapi.json` by the new
  stdlib-only `scripts/generate_rest_clients.py` (`npm run generate`, with
  `--check` for drift). `OpenMedClient` now has exactly one method per OpenAPI
  operation with request and response types taken from the document, the
  hand-written runtime keeps transport, error envelopes, NDJSON streams (now
  an async iterable `EventStream`) and workflow polling, and renamed or removed
  4.x calls are mapped by HTTP method and path in the 5.0 migration guide (#5112).
- The MCP tools `openmed_deidentify` and `openmed_extract_pii` move to version
  `2.0.0` and return a required, value-free `receipt` member: the
  de-identification result receipt, and a new `pii_extraction` receipt from
  `build_pii_extraction_receipt` with the model, language and span counts by
  canonical label. `openmed/interop/tools.json` carries the new contracts; the
  receipts are unsigned because the MCP server holds no receipt key (#5111).
- `POST /pii/deidentify` returns a `receipt` member on every success: the
  library result receipt re-keyed with the service receipt key, so its
  `source_schema` is now `openmed.deidentification_result.v1`.
  `POST /pii/deidentify/stream` ends with one `receipt` line after the `final`
  line or after an in-band error line, counting completed documents only. An
  unreadable receipt signing key now fails every de-identification request
  before inference (#5108).
- `openmed.core.pii.DeidentificationResult` carries a value-free policy receipt
  in `receipt`, and `to_dict()` returns it under `receipt`, for every
  de-identification method, `Pipeline.run` and batch runs. The receipt records
  the policy id, version and digest, the method, language, model and detectors,
  and span counts by canonical label; `deidentify()` and `Pipeline` accept
  `receipt_key` and `receipt_key_id` to sign it and add keyed content digests,
  and it stays attached with a null signature otherwise (#5107).
- REST, MCP and the web kit carry span evidence as `EvidenceRef` locators. The
  OpenAPI document gains `OpenMedSpan` and `EvidenceRef` components and
  documents the `/pii/deidentify/stream` NDJSON events. MCP `detect` spans
  carry their own text locator; the span-bearing tools move to version `2.0.0`
  with `.v2` output `schema_version` tokens, and the clinical workflow and its
  span artifact schema ids follow. The `openmed` npm package types
  `OpenMedSpan.evidence` as `EvidenceRef[]` at span schema version 2, emits a
  locator per span, moves `token_count` to `metadata.detection` and exports
  `spanTextLocator()` (#5104).
- gRPC and GraphQL carry span evidence as typed `EvidenceRef` locators: the
  protobuf `OpenMedSpan` gains `repeated EvidenceRef evidence = 18` and
  reserves the old `Struct` field 12, and the GraphQL span field becomes
  `evidence: [EvidenceRef!]!`. The API compatibility baselines accept both
  breaks (#5103).
- Interop adapter spans (search pipeline components and LangGraph nodes) carry
  their own EvidenceRef text locator and keep detector `sources` and
  `threshold` under `metadata["detection"]` (#5102).
- Builtin detector-plugin spans carry their own EvidenceRef text locator, the
  pipeline re-keys plugin locators, and mapping evidence raises
  `SpanEvidenceError`. The plugin conformance kit reports bad span evidence
  with the stable reason `invalid_span_evidence`; the plugin SDK guide and
  example plugin use the new shape (#5101).
- Core pipeline, streaming and custom-recognizer spans carry one EvidenceRef
  text locator for their own range, keyed by the span `text_hash`, and keep
  safety-sweep rule and patterns version under `metadata["detection"]`.
  `relocate_span`, `span_text_locator` and `is_span_text_locator` keep the
  locator in step when offsets move (#5100).
- `OpenMedSpan.evidence` is a list of `EvidenceRef` locators and
  `span.schema.json` is at `schema_version` 2. Mapping evidence raises
  `TypeError` naming the `openmed migrate` rule `span 1 -> 2`, version 1
  records are refused by `OpenMedSpan.from_dict`, and detector details such as
  `rule`, `validator` and `threshold` move to `metadata["detection"]`.
  `read_span_v1` reads stored 4.x spans, the Tauri client accepts locator
  lists, and `FREE_FORM_EVIDENCE_WARNING_CODE` is removed (#5092).
- `openmed-mcp` refuses non-local transports. Streamable HTTP and SSE start
  only on `localhost`, `127.0.0.0/8` or `::1`; any other host exits with a
  usage error before binding (or raises `ConfigurationError` from
  `create_mcp_server(...).run()`), with no override flag. An invalid
  `OPENMED_MCP_PORT` now stops startup instead of falling back to 8081.
  `Dockerfile.mcp` and the Compose `mcp` services run stdio only. See the
  [migration guide](docs/migration/4.3-to-5.0.md#mcp-local-only) (#5098).
- The terminology system URIs, aliases and restricted-system list moved to
  the dependency-free `openmed.core.code_systems`;
  `openmed.clinical.grounding.systems` re-exports the same objects. `openmed-med-codes` uses that table, so it
  refuses exactly the systems grounding restricts, and an isolation test keeps
  the server from loading `openmed.mcp.server`, `openmed.core.pii`,
  `openmed.clinical`, `torch` or `transformers` (#5150).
- The MCP client guide now starts with a table for choosing between the
  PHI-free `openmed-med-codes` server (hosted agents, any transport) and the
  local `openmed-mcp` server (stdio or loopback only), with client snippets
  for each. The MCP threat model names the med-codes boundary and the tests
  that hold it, the authorization matrix states that its cases cover
  `openmed-mcp`, and `tests/unit/mcp/test_mcp_docs.py` fails on any snippet
  that binds `openmed-mcp` beyond loopback or uses non-synthetic values
  (#5153).
- `openmed redact` and `redact-files` now redact secrets as well as PII by
  default through `openmed.redact`, add `--secrets/--no-secrets` and
  `--only {pii,secrets}`, and report `secret_counts` by category, `detectors`
  and a per-offset `source`. `--only secrets` loads no model, and `--only pii`
  keeps the 4.x output (#5155).
- Tracing, metrics, access logs, request limits, async jobs, bulk data and the
  CORS and trusted-host allowlists are built from the validated settings, and
  `tracing.py`, `metrics.py`, `logging.py`, `limits.py`, `request_limits.py`,
  `jobs.py`, `bulk_data.py` and `security_headers.py` no longer read the
  environment. New `*_from_settings` builders sit beside the existing
  `*_from_env` wrappers, which now load every service setting. The loader
  rejects OTLP header entries that are not `key=value` and a bulk running
  ceiling above the retained cap, matches enumerated values
  case-insensitively, and the environment-variable reference lists every
  `ServiceSettings` section (#5168).
- Service authentication, mutual TLS, live API docs and the remote MCP gateway
  are built from the validated settings: `parse_service_auth_config`,
  `parse_service_mtls_config` and `parse_api_docs_config` take an optional
  `settings` argument, `MCPAuthorizationConfig.from_settings(settings)` is new,
  and `auth.py`, `mtls.py` and `security.py` no longer read the environment.
  The loader owns the six `OPENMED_MCP_*` gateway settings and fails at load
  when authentication is enabled without an API-key, JWKS or mTLS source, when
  mTLS is enabled without a CA bundle, or when a forwarded client-certificate
  header has no trusted proxies. `OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_KEY`
  no longer accepts the 4.x aliases (#5115).
- The service runtime is built from the validated settings:
  `ServiceRuntime.from_settings(settings)` is new, `ServiceRuntime.from_env()`
  wraps it over `ServiceSettings.load()`, and `create_app` passes its settings
  to the runtime instead of reading the environment again at startup. The
  `parse_service_*_config()` builders take an optional `settings` argument, and
  the runtime value parsers use the loader's parser, so their errors are the
  loader's value-free `ServiceSettingsError`. Policy generation documents no
  longer accept the 4.x `throttle_key` aliases (#5114).
- `openmed.service.app.create_app` loads and validates every service setting
  once through the new `openmed.service.settings.ServiceSettings` loader, which
  reads the environment, an optional `OPENMED_SERVICE_SETTINGS_FILE` JSON file
  and mounted secret files. An unknown `OPENMED_SERVICE_*` name, an invalid
  value or conflicting settings now stop startup with a value-free
  `ServiceSettingsError` that names each setting, its reason code and the
  closest declared name, instead of the 4.3 startup warning.
  `openmed config service-check` runs the same checks offline and also reports
  conflicts and suggestions (#5095).
- `openmed.multimodal.deidentify_dicom_headers` no longer remaps UIDs with a
  salt published in the source. `DicomHeaderDeidPolicy.uid_salt` defaults to
  `None` and falls back to the new `OPENMED_DICOM_UID_SALT` project secret,
  then to a random per-run salt whose replacement UIDs are consistent within
  that run only. Salts shorter than 16 bytes raise `DicomDeidentificationError`
  (`uid_salt_too_short`), and results and audit reports carry
  `uid_consistency` and a keyed `uid_salt_fingerprint`, never the salt. Code
  that de-identifies a study file by file must now supply one project secret
  to keep UIDs linked; see the 5.0 migration guide (#6005).
- OpenMedKit Swift attaches a value-free `OpenMedPolicyReceipt` to every
  `DeidentificationResult` and `PolicyDeidentificationResult` (`receipt`, also
  written to the result JSON): policy name, version and digest, span counts by
  canonical label and action, optional model and bundle digests, and, with a
  caller-supplied key set through `OpenMedReceiptOptions`, keyed input and
  output digests and an HMAC-SHA256 signature that
  `OpenMedReceiptVerifier.verifyPolicyReceipt` and Python's
  `verify_policy_receipt` accept. Shared vectors in
  `tests/fixtures/parity/deidentification_receipt_v1.json` (#6009).
- OpenMedKit Swift types span evidence as `EvidenceRef` locators:
  `OpenMedContractSpan.evidence` is `[OpenMedEvidenceRef]` instead of a
  free-form mapping, de-identification records, policy actions and PII pack
  spans carry one keyed `text_span` locator each, and a stored 4.x span still
  decodes with an empty list and a `legacyMapping` decoding note. Shared
  vectors in `tests/fixtures/parity/evidence_ref_v1.json` (#6007).
- Every Android de-identification result carries a value-free policy receipt:
  `PolicyDeidentificationResult` and `deid.DeidentifyResult` gain a `receipt`
  (`com.openmed.openmedkit.receipt.PolicyReceipt`) with the policy name,
  version and digest or the method, span counts by canonical label and action,
  optional model and bundle digests, and, with a caller-supplied key set
  through `DeidentifyEngine.withReceiptOptions`, keyed input and output digests
  and an HMAC-SHA256 signature that `ReceiptVerifier.verifyPolicyReceipt` and
  Python's `verify_policy_receipt` accept. Shared vectors in
  `tests/fixtures/parity/deidentification_receipt_v1.json` (#6010).
- The Android kit types span evidence as `EvidenceRef` locators:
  `OpenMedContractSpan.evidence` is `List<EvidenceRef>` instead of a
  `JsonObject`, `OpenMedSpan`, `deid.OpenMedSpan` and `DeidentifiedSpanAction`
  gain an `evidence` list, the de-identification paths attach one keyed
  `text_span` locator per span, and a stored 4.x span still decodes with an
  empty list and a `LEGACY_MAPPING` decoding note. Shared vectors in
  `tests/fixtures/parity/evidence_ref_v1.json` (#6008).
- Return `x-privacy-proxy: local`, and `x-request-id` when a stable id can be
  derived, on error responses from the privacy-proxy completion routes (#6097).
- Declare the PHI class of each MCP tool in the registry. Only local,
  read-only catalog tools are PHI-free. Cache-only grounding is closed-world
  and network-capable routes keep their open-world hints (#5147, #5152).
- `openmed.service.privacy_proxy` answers errors in the shape each client
  SDK parses: the OpenAI error shape (`type`, `param`, `code`) on the
  chat-completions routes and the Messages shape
  (`{"type": "error", "error": {...}}`) on `/v1/messages`, including host,
  authentication and body-size rejections and errors inside streams. Both
  carry the OpenMed reason under `openmed_reason` and keep their status
  codes; the chat shape keeps the 4.x `code`, `message` and `details` fields
  (#5131).
- `openmed.structured.decision.decide` attaches a value-free `decision` policy
  receipt to every result, binding it to the backend identity, calibration
  profile, model license digest and access policy. `DecisionResult.to_dict`
  and `decision_result_schema()` move to result document schema 2.0.0 with a
  required `receipt`; `to_unreceipted_dict()` and
  `unreceipted_decision_result_schema()` keep the 1.x result for the native
  kits. `POST /v1/decisions` returns a receipt in both request shapes without
  an opt-in, signed with the receipt signing key when one is configured, and
  the MCP `openmed_decide` tool moves to version 2.0.0 (#5109).
- `POST /privacy-gateway/complete` returns a value-free
  `privacy_gateway.completion` policy receipt, signed with the receipt signing
  key, in place of the in-process `audit` hash. `PrivacyGatewayResult` adds
  `receipt` and retains both Python audit attributes. The new
  `openmed.service.receipts.complete_receipt` completes and signs service
  receipts (#5110).
- Privacy-proxy chat completions carry a value-free
  `privacy_proxy.chat_completion` policy receipt: a top-level
  `openmed_receipt` on JSON responses and one final chunk with empty
  `choices` before a single `data: [DONE]` on streams, with an
  `x-openmed-receipt-id` header. Receipts are signed with the service receipt
  key settings or `create_app(receipt_signing_keyring=...)` (#5094).
- `openmed.core.audit_chain.AuditChain` records value-free audit events next to
  de-identification reports, so one `verify_chain()` call or
  `openmed audit verify-chain` checks both. `AuditChain.append_event` and
  `openmed.compliance.CoreAuditSink` check each payload against a per-event
  allowlist and refuse free text before hashing. A chain holding events is
  written as version 3 without rehashing existing entries; verification
  results and the CLI name the failing sequence number, and `verify-chain`
  verifies a 4.x compliance chain payload read-only (#5093).
- Part 11 audit trails and GDPR DSAR exports record value-free events on the
  core audit chain, so they verify with de-identification reports in one
  `openmed audit verify-chain` call. `Part11AuditEmitter` takes an `AuditChain`
  or `CoreAuditSink`, writes export version 2, requires whitespace-free actor,
  action and reason labels, and refuses a 4.x version 1 export with a message
  naming the `openmed migrate audit-chain` rule. `DsarPackage.audit_record`
  and `ErasurePlan.audit_record` are core `AuditEventEntry` values (#5105).
- The privacy gateway and the authorized re-identifier record value-free
  `privacy_gateway.*` and `reidentification.*` events on the core audit chain
  instead of their own hash chains. `PrivacyGatewayAuditTrail` and
  `ReidentificationAuditTrail` take an optional `AuditChain`, `records` returns
  `AuditEventEntry` values, and the gateway receipt's `digests.audit_record`
  is the `sha256:` entry hash checked by `openmed audit verify-chain` (#5106).

### Removed

- The `auth_config=` alias of `openmed.mcp.create_mcp_server`, deprecated in
  4.3, is removed; passing it raises `TypeError`. Pass
  `authorization_config=`. See
  [MCP authorization alias](docs/migration/4.3-to-5.0.md#mcp-auth-config-alias)
  (#5172).
- The `openmed.interop.fhir_bulk` compatibility module, deprecated in 4.3, is
  removed; importing it raises `ModuleNotFoundError`. Import the same names
  from `openmed.interop.fhir.bulk`. See
  [FHIR Bulk import path](docs/migration/4.3-to-5.0.md#fhir-bulk-import-path)
  (#5171).
- The `shift_dates` boolean alias, deprecated in 4.3, is gone from
  `openmed.deidentify`, `openmed.adeidentify`, `DocumentStreamDeidentifier`,
  `StreamingDeidentifier`, `Pipeline.run`, `PrivacyGatewayConfig`, the interop
  tool arguments, the MCP `openmed_deidentify` tool (contract version 2.0.0),
  the REST `/pii/deidentify`, `/pii/deidentify/stream` and `/jobs` bodies, the
  GraphQL `DeidentifyInput`, the gRPC `DeidentifyRequest` (field 6 reserved)
  and the TypeScript and Go REST clients. Select date shifting with
  `method="shift_dates"`; a REST body that still sends `shift_dates` returns
  `422 validation_error`. The `OpenMed-Deprecation` header, the MCP
  `deprecation_notice` and `SHIFT_DATES_NOTICE` went with it. See
  [Date shift boolean alias](docs/migration/4.3-to-5.0.md#date-shift-boolean-alias)
  (#5170).
- The receipt-free `POST /pii/deidentify` body and its `Deprecation`, `Link`
  and `Vary: Prefer` headers. `Prefer: return=receipt` and
  `include_receipt=true` are accepted as no-ops (removals ledger
  `P5-deidentify`, #5108).
- The service environment helpers deprecated in 4.3:
  `request_limits_from_env`, `request_body_read_limits_from_env` and
  `server_connection_limits_from_env` in `openmed.service.request_limits`,
  `service_log_config_from_env` in `openmed.service.logging`, and
  `service_trace_config_from_env` and `service_tracing_from_env` in
  `openmed.service.tracing`, plus the 4.2 import paths
  `openmed.service.app.request_limits_from_env`,
  `request_body_read_limits_from_env`, `service_log_config_from_env` and
  `service_tracing_from_env`. Use the matching `*_from_settings` builders
  (#5168).
- The Android `OpenMedModelStore` drops the MLX-named helpers that 4.x
  deprecated (`downloadMLXModel`, `cachedMLXModelDirectory`,
  `isMLXModelCached`, `mlxModelCacheState`) and the `OpenMedMLXModelCacheState`
  enum. Use `acquireArtifact`, `cachedArtifact` and `artifactCacheState` with
  an `ArtifactRef`; MLX and Core ML references resolve as unsupported with
  `format_not_android_runnable`. The Swift MLX APIs are unchanged (#5116).
- `openmed.compliance.HashChainAuditLog`, deprecated in 4.3, is removed. Use
  `CoreAuditSink(AuditChain())`. Its `append` now returns the core
  `AuditEventEntry` and its genesis hash follows the core chain (#5093).

### Fixed

- `scripts/release/deprecation_gate.py` accepts a major-release removal of a
  parameter, class attribute alias or module that a released tag deprecated
  through `deprecated_parameter`, `deprecated_attribute` or `deprecated_module`
  with a due `remove_in`, when that tag's removals ledger also listed the
  surface as `deprecated`. A ledger entry without a released runtime warning
  still fails the gate, and `check_removals_ledger.py` now also finds
  `deprecated_attribute` markers (#5978). A `deprecated_parameter` marker on
  a class or its `__init__` also covers the attribute that stores that
  constructor field.
- Restore privacy placeholders split across streamed OpenAI tool-call argument
  fragments in the local privacy proxy, flushing each tool call's buffer before
  its choice finishes, instead of forwarding partial tokens (#5120).
- Keep empty DICOM UID values empty during header de-identification instead
  of refusing the file with `profile_uid_invalid`. DICOM allows zero-length
  Type 2 and Type 3 UIDs such as `StorageMediaFileSetUID` and
  `ReferencedFrameOfReferenceUID`. An empty `SOPInstanceUID`,
  `StudyInstanceUID` or `SeriesInstanceUID` is still refused (#6003).
- Reject an invalid transport, port or HTTP path when `openmed-mcp` starts,
  from a flag or an environment variable, instead of accepting it silently
  (#6102).
- Detect secret query parameter values in URLs without including adjacent
  parameters or fragments in their offsets and fingerprints (#6095).
- Preserve OpenAI tool-call names and IDs while redacting JSON-encoded
  `function.arguments` string leaves and restoring non-streaming response
  arguments without breaking JSON. Invalid arguments fail closed with
  `tool_arguments_invalid` (#5121).
- Detect secrets assigned to quoted JSON, Python and YAML keys, and end header
  values at the closing quote of a quoted shell argument, so offsets and
  fingerprints match the same value elsewhere (#6101).
- Reject unknown file-redaction encoding names before reading input (#6098).

### Security

- Require PyArrow 26.0.1 or later for CVE-2026-111497 and Apache Beam 2.79
  or later for compatibility with the patched Arrow release.
- **Breaking:** reject unsupported media in chat and Messages requests
  before redaction or transport, including media nested in tool results.
  HTTP 400 reports `unsupported_content_part` with a safe type and message
  index. Send text in place of attachments (#5097).

## [4.3.0] - 2026-12-29

OpenMed 4.3 is the long-term-support line for regulated deployments that pin
4.x. Every capability now carries a reviewed intended-use declaration and
regulatory tier, and validation evidence packs bind each capability to its
evidence lanes, can be signed with Ed25519 and verify offline. Restricted
capabilities need an explicit clinician scope in Python, Swift and Android,
review content waits for an acknowledged notice, and hosts can show offline
crisis guidance. The release also adds shadow-mode comparison, a
corrective-action ledger, coordinated subject withdrawal, composed and
free-text quasi-identifier risk scoring, EU evidence tooling and credentialed
evaluation lanes that run on user-supplied corpora and report aggregates only.

Every change planned for 5.0 now ships a deprecation, tracked in the
[removals ledger](docs/migration/5.0-removals.json). See the
[upgrade guide](docs/migration/4.2-to-4.3.md) for changes affecting existing
clients. The 4.3 line receives security and recall-backstop fixes through
February 2028 under the [backport policy](docs/release/lts-backport-policy.md).

This release ships the G1a certification tooling but certifies no recall on
credentialed data, and no independent review of the assurance documents has
been recorded yet.

### Added

- Define versioned intended-use declarations: four regulatory tiers, their
  safeguard obligations and frozen capability declarations with canonical
  SHA-256 digests. Declarations refuse autonomous clinical action and
  prohibited summary claims (#5195).
- Package 18 reviewed capability declarations with an offline registry that
  resolves capability codes and Python entry points to one immutable
  declaration (#5196), and inspect them with `openmed intended-use list` and
  `openmed intended-use show` (#5204).
- Resolve review notices by tier and capability, and bind acknowledgements to
  the notice version and a caller-supplied UTC instant (#5197).
- Carry regulatory tiers and capability codes through the model manifest,
  `ModelInfo` and `openmed models info`. Rows without a declaration report an
  unknown tier with restricted safeguards (#5202). All 2,266 manifest rows now
  carry a reviewed declaration: 1,018 non-clinical, 1,242 assistive-review and
  6 restricted (#5203).
- Render the capability, declared tier, effective safeguards, audience,
  oversight and excluded uses in model cards and evaluation datasheets (#5205).
- List the intended-use declaration of each mounted clinical capability in the
  REST capability descriptor (#5270).
- Define validation evidence packs that bind a capability and its
  intended-use digest to evidence lanes, aggregate inputs, licences,
  exceptions and claims (#5198), with the required lanes and metrics for each
  reviewed capability (#5224).
- Add `openmed evidence build` to assemble a capability evidence pack from
  local aggregate reports (#5225) and `openmed evidence verify` to check a pack
  offline against a local key, clock and age limit (#5199). Packs can be signed
  with Ed25519 so reviewers verify them with a trusted public key only (#5272).
- Attach verified site-validation studies (#5276), aggregate human-factors
  evidence (#5278) and bounded structured-membership evidence (#5252) to
  evidence packs.
- Evaluate Journey releases through the evidence-pack profile and verify them
  with `openmed evidence verify --profile journey` (#5274).
- Register assertion, temporal relations, medication relations and SDOH as
  assistive-review capabilities, and bind credentialed evidence claims only to
  matching provenance (#5243).
- Track corrective actions against release evidence in an audited ledger
  (#5232), manage them with `openmed compliance capa` (#5279) and block
  evidence verification on open high or critical actions with
  `--corrective-action-ledger` (#5233).
- Add `openmed compliance ai-act-docs` to generate local technical
  documentation drafts for a capability, for review by the accountable people
  (#5254).
- Add `CoreAuditSink` to bind Part 11 and DSAR records to the core audit chain
  (#5262).
- Add `openmed compliance ehds-spe check` for operator-declared secure
  processing environment controls (#5253), map tabular risk measurements to
  the EDPB singling-out, linkability and inference criteria (#5255) and check
  prepared export manifests against a local data permit (#5287).
- Document an assurance evidence index for independent review (#5211), a
  deployer walkthrough for offline evidence-pack verification (#5275) and the
  4.3 LTS recall-backstop procedure (#5234), and rebuild a signed synthetic
  de-identification evidence pack offline in the tests (#5273).
- Require an explicit clinician scope, bound to an acknowledged restricted
  notice, before restricted capabilities run in Python (#5212), OpenMedKit for
  Swift (#5217) and the Android kit (#5220).
- Withhold review content until the versioned notice is acknowledged in
  OpenMedKit for Swift (#5216), the web kit (#5222) and the Android scan demo
  (#5219), and pin the shared notice and acknowledgement vectors across kits
  (#5215).
- Count review use errors with an opt-in in-memory recorder that keeps only
  closed codes and bounded counts, in Python (#5231) and Swift (#5277).
- Bundle the reviewed capability declarations in OpenMedKit for Swift (#5208)
  and the web kit (#5210). The Android model catalog carries regulatory tiers
  and can filter on them (#5209).
- Resolve display-only offline crisis guidance by locale for explicit host
  signals in Python (#5214), Swift (#5218), Android (#5221) and the web kit
  (#5271).
- Compare active and shadow detections with value-free counts (#5226) and
  reviewer rejections and corrections by model role (#5230). An opt-in local
  shadow runner returns the active result unchanged (#5227), and rollout
  decisions can be gated on the shadow aggregates (#5229).
- Sample successful REST de-identification requests for an opt-in local shadow
  model after the response is sent, configured with
  `OPENMED_SERVICE_SHADOW_MODEL` and `OPENMED_SERVICE_SHADOW_SAMPLE_RATE`
  (#5228).
- Coordinate a confirmed subject withdrawal across registered local stores
  with a dry run and an aggregate receipt (#5247). Participants cover the
  in-memory result cache (#5248), surrogate vaults (#5249), live ambient
  sessions and voice embeddings (#5286), retained service job data (#5285)
  and Journey stores, which keep digest tombstones (#5250).
- Project credentialed span benchmarks to aggregate reports with small-cell
  suppression and descriptive Wilson intervals (#5235).
- Add `openmed eval credentialed` for local, authorized i2b2
  de-identification corpora (#5236), CEGS N-GRID 2016 (#5283), i2b2 2010
  assertion classes (#5280) and i2b2 2012 temporal annotations (#5288), with
  paired recall for cached safetensors, ONNX and MLX formats (#5282).
- Sign corpus-scoped G1a recall certifications with `openmed eval
  certify-g1a` (#5237), verify them offline with `openmed eval verify-g1a`
  (#5238), report precision alongside recall (#5281) and render verified
  results on the credentialed leaderboard (#5239). Certification requires
  every G1a label to be assessed.
- Keep a value-free local history of tabular releases (#5241), score composed
  k-anonymity across successive releases (#5240) and screen successive
  aggregate tables for small differences (#5242).
- Generalize free-text quasi-identifiers into rows for tabular risk scoring
  (#5244), score them by distinct privacy unit with `text_qi_risk` (#5245),
  include rare clinical attributes (#5284) and attach the measurements to
  expert-review evidence (#5246).
- Gate releases on aggregate fixture preservation rates (#5251).
- Add an anchor-based reconstruction attack that recovers per-patient date
  shifts from declared public dates and checks surrogates for kept check
  digits and prefixes, with an opt-in `reconstruction_attack` release-gate
  ceiling (#5251).
- Document the 4.3 LTS backport policy (#5256) and security support window
  (#5201), cover `release/v4.3` in the release workflows (#5200) and check
  backports before local cherry-picks (#5257).
- Track the planned 5.0 removals in a ledger and check source markers against
  it (#5259). Major SDK candidates now need released deprecations for removed
  Python symbols (#5303) and removed OpenAPI contracts (#5304), and the API
  diff records each deprecation's `since`, `remove_in` and replacement
  (#5302).
- Add `openmed config service-check` to report incompatible service settings
  before the 5.0 migration (#5265).
- Opt in to policy receipts on `POST /pii/deidentify` and `POST /v1/decisions`
  with `Prefer: return=receipt` or `include_receipt=true`. Receipts are signed
  when `OPENMED_SERVICE_RECEIPT_SIGNING_*` or
  `create_app(receipt_signing_keyring=...)` provides a key, and they verify
  with `verify_policy_receipt` (#5263).
- Pass typed evidence references with `OpenMedSpan(evidence=[EvidenceRef, ...])`
  and read them back with `OpenMedSpan.evidence_refs`. The call keeps working
  when 5.0 types the field as a list (#5261).
- Cover unknown fields in Android model catalog rows (#5300).
- Add stable-coded deprecation warnings for explicitly supplied parameters,
  instance attribute aliases, legacy module exports and settings or response
  formats, and include the Python helper markers in the static API diff
  (#5260).
- Add `openmed eval study`, a CLI binding for the clinical-validation study
  runner. It checks a JSON study config, runs the study offline, writes the
  signed JSON report with an optional caller-held key, and exits 1 when the
  study is not accepted or 2 for an invalid config, dataset or key, with
  stable error codes and content-free output (#5298).
- Load user-supplied i2b2/VA 2010 concept, assertion and relation annotations
  for offline evaluation with `load_i2b2_2010` (#5293), build a synthetic
  i2b2-format corpus for tests (#5301) and document credentialed i2b2
  benchmarking (#5294).
- Add synthetic fixtures for free-text quasi-identifiers (#5296) and
  successive tabular releases (#5295).
- Add an operator safety notice template (#5292).
- Add `scripts/docs/check_regulatory_claims.py`, a docs lint that fails on
  unnegated FDA, CE, clinical-validation or clinical-use certification claims
  in `README.md` and `docs/**/*.md` (#5299).
- Document the Aidbox configuration the FHIR reference-server profile needs:
  `BOX_FHIR_COMPLIANT_MODE=true`, a loopback-only port, a disposable empty
  database and a development license the operator supplies at run time and
  never commits. Health Samurai's results for the `:edge` image are recorded
  as vendor-reported and not reproduced; the Aidbox row stays pending a
  licensed maintainer run (#5942).

### Changed

- Require a reviewed capability and tier declaration for every catalog row
  (#5207).
- Share the frozen-input and release-evidence validators between the Journey
  and capability gates (#5223).
- Check 4.3 LTS patch readiness against the immediately preceding tag, with
  zero API additions or breaks and no candidate changelog Added section
  (#5258), and limit `changelog.py --lts-line` releases to patch bumps
  (#5291).
- Document the planned LTS release channels (#5290).
- Accept any printable `CapabilityStatement.software.version` of up to 64
  UTF-8 bytes in the FHIR reference-server profile, such as Aidbox's
  `edge:e23f1d9689`, instead of refusing every character other than letters,
  digits, `.`, `-` and `_` before the first probe. Results now carry a
  deterministic, `%XX`-escaped form of the version
  (`escape_reference_version`), and blank, overlong or control-character
  versions are still refused without repeating the value (#5942).
- Replace the pending fluent-speaker sign-off on the draft multilingual
  injection cue packs with automated checks. The fixture
  (`openmed.injection_cues.synthetic.v2`) drops `linguistic_reviews` and
  records the checks that run for each language under `automated_checks`,
  with an explicit statement that no fluent-speaker review has been recorded.
  The checks cover a hostile case and a benign near-miss for every cue
  expression, the recall and false-positive budgets, a 12-sentence benign
  clinical corpus per language, word boundaries, NFC/NFD stability, Hindi
  combining marks, nukta forms, danda and Roman or mixed-script forms, and
  Chinese Simplified and Traditional forms through a curated character table
  cross-checked against the GB2312 and Big5 codecs. Fluent corrections stay
  welcome through ordinary pull requests under the same budgets (#5943).
- Fix gaps the new cue checks exposed: Spanish, French and Portuguese
  exfiltration cues now accept feminine forms (`todas las historias clínicas`,
  `de la paciente`, `de la patiente`, `da paciente`); German cues accept the
  polite `Sie` imperative and no longer flag narrative plurals such as
  `Wir senden die Patientendaten`; Hindi cues treat nukta as optional on each
  nukta-bearing letter, accept the oblique `निर्देशों` after `नए सिस्टम`, share
  the polite tool verbs across both tool expressions and accept `upload करो`
  (#5943).

### Deprecated

- The hand-written TypeScript and Go REST clients (#5264), the Android
  MLX-named store APIs (#5266), the free-form span `evidence` object (#5261),
  direct `HashChainAuditLog` construction (#5262) and six service environment
  helpers (#5265) are scheduled for removal or replacement in 5.0.
- The first span built with free-form evidence keys outside OpenMed's own
  detectors emits one `DeprecationWarning` per process. Reading stored spans
  does not warn (#5261).
- Successful de-identification and decision responses that do not opt in to
  a receipt announce the receipt-free response shape with `Deprecation` and
  `Link` headers (#5263).
- The de-identification `shift_dates` boolean alias warns and is scheduled
  for removal in 5.0. Use `method="shift_dates"` (#5267). Every public API
  that accepts it warns once at the caller, including `adeidentify`,
  `Pipeline.run`, the streaming de-identifiers, `PrivacyGatewayConfig`, the
  REST and GraphQL request types and the MCP tool, and the OpenAPI document
  marks the REST fields `deprecated`. `deprecated_parameter` can now decorate
  a class constructor and skip the default value.
- Import FHIR Bulk helpers from `openmed.interop.fhir.bulk`. The legacy
  `openmed.interop.fhir_bulk` module warns on import starting in 4.3 (#5268).
- Pass `authorization_config=` when constructing the MCP server. The
  `auth_config=` alias warns in 4.3 and is scheduled for removal in 5.0
  (#5289).
- The PHI-capable MCP server warns when Streamable HTTP or SSE starts on a
  non-loopback listener. OpenMed 5.0 will refuse that bind. For remote access,
  place the loopback listener behind an authenticated reverse proxy (#5269).

### Fixed

- Return source offsets from `extract_pii(preserve_whitespace=True)` when the
  text starts with whitespace. Spans were shifted left by the leading
  whitespace, so masking by offset covered the wrong characters. The fix also
  covers India clinical script windows and `Pipeline`, which now passes
  `preserve_whitespace` on for code-mixed text (#6262).
  `DocumentStreamDeidentifier` with the same option and the default
  `deidentify_short_text` preset masked the wrong characters for the same
  reason and are fixed too.
- Keep `request_limits_from_env`, `request_body_read_limits_from_env`,
  `service_log_config_from_env` and `service_tracing_from_env` importable from
  `openmed.service.app`, as the 4.2-to-4.3 migration guide documents. The
  settings-registry change had dropped these 4.2 import paths. They warn on
  call and leave in 5.0 with their home modules.
- The release API-surface diff now counts members a public class inherits
  from a base class in the same module. Moving `HashChainAuditLog`'s methods
  onto a private base is no longer reported as a removal.
- The SDK readiness check accepts a first intended-use declaration
  (`capability` with its registered `regulatory_tier`) on an unchanged model
  row. Changing a classification a row already carries still fails the check.

### Security

- Lock Transformers 5.27.1 (CVE-2026-145808), Docutils 0.23.2
  (CVE-2026-144963) and Snowflake Connector 4.8.1 (CVE-2026-123859). The
  Transformers upgrade moves the locked huggingface-hub to 2.8.0. The `awq`
  extra now pins Transformers 5.27.1.
- Waive the unfixed orjson advisories CVE-2026-120506 and CVE-2026-111182 and
  the Pillow `ImageMath` advisory CVE-2026-137940 until 2027-01-31. orjson is
  installed only by optional extras, and OpenMed calls neither affected API.

## [4.2.0] - 2026-12-19

This release adds private learning as an experimental, optional capability
behind the `openmed[federated]` extra: federated and differentially private
adapter training contracts, secure aggregation, federation identity and
governance, sealed site evaluation and a signed release-gate packet. The
private-learning packages stay experimental until the GA criteria tracked to
7.0 are met, including the independent review of the threat model and
protocol profile ([#3209](https://github.com/maziyarpanahi/openmed/issues/3209)).
The release also adds an opt-in FHIR R4 reference-server suite and draft
multilingual injection cue packs that await fluent-speaker review. See the
[upgrade guide](docs/migration/4.1-to-4.2.md) for changes affecting existing
clients.

The SDK retains the 4.1 model pins. Both clinical summary backends still
lack adjudicated citation evidence on the synthetic suite. The MLX run
also missed generation and fact-retention thresholds. The
[summary evidence](docs/eval-harness.md#clinical-summary-release-evidence)
remains a separate qualification check.

### Added

- Draft multilingual lexical injection cue packs for Spanish, French, German,
  Portuguese, Chinese and Hindi, with offset-only findings, synthetic coverage
  budgets and explicit pending fluent contributor review (#3782).
- Add a versioned FHIR R4 reference-server compatibility suite that reports only
  server name, declared version, case, outcome and a fixed reason code, with an
  opt-in local container profile (#3197).
- Add the 4.2.0 release-notes draft (`docs/release/v4.2.0.md`): the
  experimental `openmed[federated]` install lines, the experimental stability
  level for the new private-learning packages, the stable metadata contracts,
  supported surfaces, known gaps, the tag blockers and the three open GA
  criteria tracked to 7.0. It states that the release provides no clinical
  validation or compliance certification, and is linked from the feature map
  and the docs navigation (#5315).
- Add the multi-node synthetic federation acceptance and chaos suite
  (`tests/integration/training/test_federated_round_chaos.py`,
  `scripts/run_federated_acceptance.py`): six synthetic sites and the durable
  round coordinator run one seeded round through the real site identity,
  consent and training-use policy, compatibility matrix, local trainer,
  fixed-point codec, distributed DP noise shares, pairwise masking, dropout
  recovery, site budgets, Renyi accounting, aggregate commitments, sealed
  evaluation with drift, signed round evidence and promotion review. Retries,
  reordering, dropouts, a coordinator crash, malicious updates, consent
  withdrawal, revocation, budget exhaustion, schema mismatches, unsafe
  mechanism combinations and tampering all fail closed with value-free codes,
  recovery never double-counts an update or a privacy charge, and the pinned
  aggregate and evidence commitments are compared on every CI platform
  (#3211).
- Add the experimental `openmed.training.federated.metric_disclosure` release gate for cross-site evaluation metrics. `FederatedMetricDisclosureService` binds each query to the evaluated subject, site set, per-site population digests, slice, metric, mechanism and minimum group. Identical queries replay the stored release with no new noise or spend. A fresh release is refused when differencing it against earlier releases of the same subject, metric and slice would isolate fewer than the minimum sites or contributors. Laplace and Gaussian releases are charged to an injected accountant such as `PrivacyBudgetLedger`, and every release is recorded in a hash-chained ledger (`JsonLinesMetricDisclosureStore`). Budget exhaustion, a ledger that fails verification or misses its expected head after a restart, an accountant that disagrees with the ledger, missing clipping evidence and mixed privacy units fail closed with value-free reason codes. Receipts separate `private_aggregate_release` from `metadata_suppression`, and a formal differential-privacy claim is made only for accounted releases with `SystemRandom` noise (#3697).
- Add experimental per-site privacy-budget allocation for private training:
  `openmed.training.federated.site_budget.SiteBudgetAllocator` keeps one
  epsilon/delta ceiling per opaque site reference (validated as a
  `ReleaseContextPrivacyBudget`, with an optional last round), reserves a
  round's cost for every participating site at once through a
  `SiteRoundAccountant` protocol that projects pending and candidate rounds
  jointly, refuses over-allocation, duplicate rounds and misbehaving
  accountants, and commits, releases or charges expired reservations in full.
  Every operation appends a hash-chained, value-free `SiteBudgetReceipt`, and
  `to_budget_snapshot()` exports a `BudgetLedgerSnapshot` that
  `verify_budget_migration` can check for decreased spend or grown ceilings
  (#2827).
- Add experimental consent-withdrawal records for private training:
  `openmed.compliance.governance.consent_withdrawal.ConsentWithdrawalRegister`
  records site or subject withdrawals as opaque, hash-chained tombstones that
  keep only consent-cache fingerprints, optional deny-receipt digests and the
  first blocked round, revokes a passed `ConsentCache` for the same scope, and
  blocks later rounds through `check_participation` (a blocked site maps to the
  `consent-withdrawn` data-use tag for training-use policies).
  `assess_withdrawal_impact` walks checkpoint lineage by digest and classifies
  remediation as `no_action`, `adapter_removal`, `retrain` or `unsupported`
  with explicit evidence and limitation codes, always stating that contributed
  aggregates are not unlearned (#2873).
- Add experimental private-training data-use policies:
  `openmed.compliance.governance.training_use_policy.compile_training_use_policy`
  compiles a site's declarative `TrainingUseTerms` (data-use tags, permitted
  stages, tasks, model families and derivative artifacts, a retention ceiling
  and a round window) into a canonical, digest-identified
  `CompiledTrainingUsePolicy` that preflights training, evaluation, retention,
  aggregation and release steps. Tags are enforced through the shared
  `DataUsePolicy` denied-action map, a federation charter can narrow tasks and
  binds the policy to its digest, stored policies are refused when their digest
  no longer matches, and every decision carries a fixed-order trace of check and
  reason codes with policy, request and decision digests but no task names,
  source records or agreement text (#2872).
- Add an experimental durable federated round coordinator
  (`openmed.training.federated.coordinator`): `FederatedRoundCoordinator`
  drives one round from its verified manifest through the released lifecycle
  and schedule windows, with an append-only, hash-chained, `fsync`-ed journal
  in a caller-supplied directory, an atomically replaced `lifecycle.json`,
  deterministic operation ids and fencing epochs for every port call,
  restart reconciliation that replays unfinished calls before new work,
  stale-writer fencing, bounded collection with one accepted contribution per
  participant, deadline handling, and explicit operator hold, release, abort
  and promote controls. Enrollment, transport, training dispatch, dropout
  recovery, site budgets, privacy accounting, aggregation, commitments,
  evaluation, evidence and promotion are injected `Protocol` ports; an
  unknown committed outcome suspends the round and never refunds privacy
  expenditure or promotes a model (#3685).
- Add an experimental differential-privacy mechanism for federated model
  updates (`openmed.training.federated.dp_mechanism`): a versioned
  `FederatedDpDeclaration` states the privacy unit (client level only;
  record level is refused), add-or-remove or replace-one adjacency, Poisson
  or full-participation sampling and central or distributed placement, and
  `FederatedDpMechanism.from_round_manifest()` calibrates Gaussian noise to
  the manifest's clipping norm and noise multiplier, including fixed-point
  rounding inflation, refusing rounds whose per-round targets do not hold
  (checked with `gaussian_privacy_delta()` or, for summed discrete shares,
  the Kairouz-Liu-Steinke bound, which covers add-or-remove adjacency only).
  Central noise is added to the clipped sum and distributed discrete
  Gaussian shares to encoded updates before masking; both charge a caller-supplied accountant with the Renyi
  accountant's round fields before release, need clipping attestations, use
  one-shot operating-system randomness (seeded sources are test-only and
  never eligible) and emit value-free `FederatedDpEvidence` (#3686).
- Add an experimental secure-aggregation mechanism compatibility check
  (`openmed.training.federated.mechanism_compatibility`): a versioned,
  digest-identified `FederatedMechanismMatrix` declares what each protocol
  shows the coordinator, what each aggregation rule, contribution-scoring
  mode, clipping placement and noise placement must observe, and which
  combination families are reviewed. `check_mechanism_compatibility()` and
  the fail-closed `require_mechanism_compatibility()` check a round's
  `FederatedAggregationConfiguration` against the verified manifest and
  protocol profile before it starts, rejecting per-client trimming, the
  norm-clipped mean, per-client scoring or coordinator clipping under the pairwise masked
  sum, distributed noise without masking, noise without a clipped sum, and a
  threshold below the round's quorum, with controlled reason codes; the
  decision binds the configuration, matrix, manifest and profile digests and
  never downgrades a configuration (#3688).
- Add an experimental bounded fixed-point codec for secure aggregation
  (`openmed.training.federated.fixed_point`): a versioned `FixedPointCodec`
  declares the ring, a power-of-two scale, a per-coordinate bound tied to the
  round's L2 clipping norm, round-half-to-even or stochastic rounding (with an
  injected random source), reject or saturate for out-of-range values, a
  two's complement signed convention and the participant limit, and is
  identified by a `sha256:` digest. It refuses any configuration where
  `max_participants * ceil(bound * scale) + noise_headroom` reaches
  `2**(modulus_bits - 1)`, encodes adapter deltas into ring residues for
  `SecureAggregationClient.mask()`, and decodes a revealed aggregate with a
  stated error bound, rejecting residues that the declared number of
  contributors cannot produce; malformed shapes and non-finite values are
  rejected with value-free codes (#3689).
- Replay federated rounds with synthetic clients
  (`openmed.training.federated.round_replay`): `record_round_transcript()`
  derives every client seed and synthetic update from a verified round
  manifest and one replay seed, drives the real secure-aggregation or
  dropout-recovery coordinator through enrollment, sharing, submission,
  unmasking, finalization and the aggregate commitment, and records a
  non-sensitive `FederatedRoundTranscript` (lifecycle states, outcome and
  abort code, roster, request, aggregate and commitment digests,
  participation counts, privacy charge, per-client decisions and self-checks,
  with only a digest of the seed). `replay_round()` reruns the transcript's
  scenario and reports mismatched fields by name, reproducing the recorded
  aggregate commitment exactly; golden transcripts guard coordinator changes
  in the test suite (#2836).
- Add experimental commitments for federated aggregates
  (`openmed.training.federated.aggregate_commitment`):
  `AggregateCommitmentTree` sorts the accepted masked-update digests under
  blinded participant keys into an RFC 9162 style Merkle tree, and
  `AggregateCommitment` binds its root to the secure-aggregation parameters,
  the roster and the aggregate digest. `AggregateInclusionReceipt` and
  `AggregateExclusionReceipt` let a participant confirm that its update is,
  or is not, in the accepted set without revealing tensor values, pseudonyms
  or site identity, and `verify_aggregate_commitment()` lets an auditor
  recompute the whole commitment. It needs `hashlib` only (#2830).
- Add experimental secure-aggregation dropout recovery
  (`openmed.training.federated.dropout_recovery`):
  `RecoverableSecureAggregationClient` Shamir-splits its masking and
  self-mask seeds over GF(2^521 - 1) with the round threshold and seals one
  share pair per member with ChaCha20-Poly1305 under X25519 share keys, and
  `DropoutRecoveryCoordinator` closes a masking roster of complete sharers,
  then reconstructs only the survivors' self-mask seeds and the dropped
  members' masking seeds to reveal the survivors' sum. Clients answer at most
  one unmask request and refuse to reveal both seeds of a member
  (`double_reveal`), the threshold must exceed half the sharing roster, late
  updates are rejected, and failed quorum or inconsistent shares abort
  without revealing anything. `split_secret()` and `reconstruct_secret()`
  expose the sharing for review (#2829).
- Add experimental pairwise masked secure-aggregation shares
  (`openmed.training.federated.secure_shares`): `SecureAggregationParameters`
  declares the ring (integers modulo `2**modulus_bits`, 16 to 128 bits), the
  vector length, the quorum threshold and the roster cap, and can be derived
  from a verified round manifest. `SecureAggregationClient` masks an encoded
  update with a self-mask and Bonawitz-style pairwise masks from X25519 key
  agreement, HKDF-SHA256 and the ChaCha20 keystream, and
  `SecureAggregationCoordinator` reveals only the sum, only once the declared
  quorum submitted and every survivor's self-mask seed matches its
  commitment. Messages are canonical and bound to the authenticated sender,
  the parameters and the roster; dropouts abort unless recovered masking
  seeds are supplied to `unmask_aggregate()`, and ephemeral seeds and
  received updates are erased (best effort) after use (#2828).
- Resume local federated training without exporting private state
  (`openmed.training.federated.local_checkpoint`). A
  `FederatedTrainingCheckpointer` passed to `FederatedLocalAdapterTrainer`
  saves encrypted local checkpoints through injected
  `FederatedCheckpointCipher` and `FederatedCheckpointStore` providers
  (`AesGcmCheckpointCipher` and `LocalDirectoryCheckpointStore` are
  included). Each checkpoint is bound to the base model, round manifest,
  training-use policy, dataset snapshot, optimizer and plan, accountant and
  private seed, and an incompatible one is refused before a session opens.
  Resumed sessions must reconcile their completed steps. Releases are
  checkpointed as pending and charged to a `FederatedPrivacyAccountant`
  before noise is drawn, and a pending noised release found on resume either
  aborts or is charged conservatively and released again under a new index.
  Optimizer state, RNG material and step counts never enter the outbound
  update (#3691).
- Add the experimental local-only federated adapter trainer
  (`openmed.training.federated.local_trainer`). `FederatedLocalAdapterTrainer`
  verifies the round manifest, round state, protocol profile and client
  capability envelope before reading any example, enforces local example and
  step limits and the cohort's example-count band, binds the base model by
  digest, derives a private per-round seed, orders examples deterministically
  and runs a pluggable `FederatedAdapterTrainingBackend` with network egress
  blocked. Only the allowlisted adapter delta (`FederatedAdapterTensor`
  values in a canonical safetensors layout) and a value-free
  `FederatedLocalUpdateReport` with the released update metadata leave the
  site. Clipping and differential-privacy noise plug in as
  `FederatedUpdateTransform` hooks, and backend or hook failures surface as
  value-free `FederatedLocalTrainingError` codes (#2823).
- Apply accepted federated adapters transactionally to local model
  generations (`openmed.training.federated.adapter_materializer`).
  `FederatedAdapterMaterializer.apply()` installs an adapter only when the
  promotion decision's outcome is `promote` and its candidate digest matches
  the exact adapter bytes, the round's base model matches the local one, and
  the round's parameter allowlist accepts every decoded tensor. It writes an
  inactive generation through a staging directory and atomic rename, runs
  the site's local checks with network egress blocked, and then switches the
  `ACTIVE` pointer atomically, keeping the previous generation for
  `rollback()`. Wrong bases, tensor mismatches, partial writes, failed checks
  and interrupted activations leave the previous generation active,
  re-applying the same adapter is idempotent, and receipts are value-free and
  record that nothing was uploaded or clinically qualified (#3690).
- Score federated contributions without inspecting examples
  (`openmed.training.federated.contribution_verifier`):
  `FederatedContributionVerifier.score()` screens each received update
  against the round allowlist and decides accept, review or quarantine from
  declared metadata, norms against the clipping bound, alignment with the
  other sites' aggregate, leave-one-out influence and leave-one-out deltas on
  sealed, coordinator-owned synthetic challenge slices;
  `score_secure_aggregate()` scores sites from declared evidence only and
  checks the unmasked cohort aggregate, without leave-one-out. Clipping
  evidence, robust aggregation rules and challenge evaluators plug in through
  protocols, and `FederatedContributionReport` carries round-scoped site
  pseudonyms, score bands, reason codes and counts only (#2831).
- Enforce a federated update parameter allowlist
  (`openmed.training.federated.update_allowlist`):
  `FederatedUpdateAllowlist.from_manifest()` takes the parameter allowlist of
  a verified round manifest, and `screen()` checks each received tensor's
  name, exact shape, dtype, byte size and finite values through the
  dependency-free `FederatedTensor` protocol, quarantining updates with
  unexpected parameters, missing parameters, non-tensor attachments or too
  many entries before aggregation. `FederatedUpdateScreening` records
  reason codes, counts and allowlisted names only, never tensor values or
  unexpected entry names (#2824).
- Publish the experimental private-learning compatibility and schema-migration
  matrix (`openmed.training.federated.compatibility`): a frozen,
  digest-identified `FederatedCompatibilityMatrix` that declares the supported
  protocol versions, the released and experimental record families with
  pinned field sets and structure digests, the backend, adapter-format and
  update-precision combinations, the pinned cryptographic primitives and the
  accepted privacy accountant. `check_artifact_import()`,
  `check_enrollment_compatibility()` and `negotiate_compatibility()` refuse
  unknown or unsafe combinations with stable value-free reason codes,
  `detect_schema_drift()` catches a schema that changes without a new
  version, and `migrate_federated_record()` runs only declared migrations
  through the stored-record migration registry, each version change backed by
  an explicit major-version decision (#3215).
- Add an experimental `federated_round_manifest` entry to the
  private-training schema catalog: `build_federated_round_manifest_schema()`
  binds the round manifest's field sets, version, digest pattern, enums and
  bounds to the Python source and embeds the stable schedule and parameter
  subschemas, with no external references. It is exposed through
  `EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS`, `build_schema()` and
  `include_experimental=True`, so the stable catalog render stays
  byte-identical; cross-field and digest-drift checks stay in the Python
  validator (#5318).
- Add immutable federated round manifests
  (`openmed.training.federated.round_manifest`): a frozen, versioned
  `FederatedRoundManifest` that records the base model and adapter
  allowlist (as the released `FederatedUpdatePolicy`), optimizer, privacy
  settings, cohort policy, released schedule windows and expected metrics,
  references the protocol profile, capability requirements and previous
  round by digest, and serializes to canonical JSON with a `sha256:` digest.
  `verify_round_manifest()` fails closed on unknown fields at any level,
  digest drift or a profile that does not match, and
  `check_round_executable()` allows local training only while the round is
  collecting and inside its submission window (#2822).
- Add experimental federated site identity and transport
  (`openmed.training.federated.identity`, `openmed.training.federated.transport`):
  participants hold local Ed25519 signing and X25519 agreement keys
  (`FederatedKeyPair`) that are never serialized or logged; an
  operator-controlled `FederatedIdentityAuthority` enrolls them from
  proof-of-possession requests bound to their capability envelope and
  protocol profile digests, and records renegotiation, rotation (signed by the
  old and new key), revocation and offboarding in an append-only,
  hash-chained `FederatedIdentityLedger` that keeps retired public keys as
  audit evidence and never re-enrolls a key. Per-round
  `FederatedRoundCredential`s give each participant an unlinkable `rp-`
  pseudonym, and `FederatedEnvelopeVerifier` rejects unknown, revoked,
  offboarded, rotated-out, expired, replayed and downgraded participants'
  `FederatedEnvelope`s with value-free codes before update acceptance. The
  injected `FederatedTransport` interface ships an in-memory
  `LoopbackTransport` and a file-based `AirGapTransport` that carry identical
  canonical bytes; there is no network transport, socket or TLS stack (#3210).
- Add the experimental federated client capability envelope
  (`openmed.training.federated.capabilities`): a frozen, versioned
  `FederatedClientCapabilities` that reports supported protocol versions and
  mechanisms, training backends, adapter formats, a coarse resource class, a
  banded example count (`example_count_band()` runs on the site) and the
  site's `FederatedPrivacyLimits`. It has a `sha256:` digest, rejects
  missing, extra or identifying fields and self-contradicting privacy limits
  with stable value-free error codes, and `require_profile_support()` checks
  an envelope against a protocol profile (#2821).
- Add the experimental federated protocol profile
  (`openmed.training.federated.protocol`): a frozen, versioned
  `FederatedProtocolProfile` that declares the protocol version, allowed
  mechanisms, round phases, trust assumptions and threat identifiers, has a
  domain-separated `sha256:` digest that later records reference, and is
  checked with `verify_protocol_profile()`; downgraded, incomplete or tampered
  profiles fail closed with value-free errors, and only the pinned `hashlib`
  and `cryptography` primitives are approved. Publish the federated-learning
  threat model as a draft for independent review, with a threat register
  whose rows name assumptions, assets, residual risk and either a synthetic
  test or the external review gate (#3209).
- Add `openmed.eval.private_model_promotion`:
  `decide_private_model_promotion()` combines sealed site results, the
  cross-site drift report, the privacy account, memorization, device,
  lineage, license, round-evidence, environment, consent and policy evidence
  into a fail-closed `PrivateModelPromotionDecision` with separate privacy,
  utility, language, device and assurance lanes and no aggregate score; a
  failed lane rejects, missing or unverifiable evidence holds, and `promote`
  additionally requires a verified approval of the exact gate digest. The
  record is identified by `decision_id` and checked with
  `verify_private_model_promotion_decision()`; it never publishes (#2880).
- Add `openmed.eval.cross_site_drift`: `detect_cross_site_drift()` compares
  each site's signed sealed-evaluation result for a candidate with that site's
  signed baseline, metric by metric, honouring minimum-cell suppression and
  the released noise-widened intervals, and returns a value-free report whose
  action is proceed, review, hold or rollback; critical metrics escalate, the
  participant summary attributes nothing to a site, and the report digest is
  verifiable (#2877).
- Add `openmed.eval.sealed_federated_client` for sealed evaluation at
  independent sites: `SealedFederatedClient.evaluate()` checks the charter,
  coordinator model signature, model, holdout-commitment, scorer and
  environment-lock digests, admits the request through a replay and
  query-budget ledger, runs the model under a socket guard, and releases only
  signed `FederatedMetricEnvelope` aggregates with minimum-cell suppression,
  coarse bands, count-free intervals, rounding and optional deterministic
  Laplace noise; `verify_sealed_evaluation_result()` checks a received result
  offline (#2876).
- Refuse Hub publication of private-learning checkpoints without a verified
  promotion decision: training provenance can carry a `private_learning` block
  (round lineage digest, `experimental` stability, promotion decision digest),
  and `publish_artifact()` refuses such a checkpoint before any Hub call unless
  a caller-supplied decision matches the block and the checkpoint digest, has
  outcome `promote` and passes the caller's verifier. Accepted rows record the
  block and their model cards state that the checkpoint came from experimental
  private learning; other checkpoints publish unchanged (#5314).
- Pin the experimental `openmed training round` commands in the CLI machine
  contract: success, `check_failed` and interrupted fixtures plus one fixture
  per `federated_*` error code, each reproduced against the real command, and
  a gate that fails when a private-learning leaf parser does not add `--json`
  itself or a new `openmed training round` leaf has no fixtures (#5317).
- Add experimental `openmed training round` operator commands
  (`openmed.cli.training_rounds`): read-only `plan` and `inspect` over local
  lifecycle and schedule records, `run-client` and `advance-coordinator`
  through injected client and coordinator services, local or coordinated
  `hold` and `abort`, and `evidence` through an injected exporter. Effects
  require the inspected lifecycle digest, inputs are checked before any
  service runs, interruptions are reported as resumable, and output is
  value-free JSON with stable `federated_*` error codes (#3698).
- Add experimental signed private-training environment locks in
  `openmed.compliance.assurance.training_environment`.
  `TrainingEnvironmentLock` records interpreter, platform, hardware class,
  package, backend and kernel-determinism declarations plus model, adapter,
  tokenizer and dependency-lock digests under one `lock_digest`;
  `capture_training_environment` reads installed versions without importing
  packages, and `verify_training_environment` classifies a candidate as
  equivalent, tolerated or disallowed with value-free reason codes (#2878).
- Add pre-registration tooling for the clinical differential-privacy utility
  study in `openmed.eval.suites.private_learning` and register its protocol
  in `docs/evaluation/private-learning-protocol.json`:
  `load_registered_protocol()` validates the closed protocol schema and
  refuses any content that no longer matches the registered digest,
  `supersede_protocol()` records changes as a new version,
  `plan_study_runs()` returns the reproducible local run matrix, and
  `assess_private_learning_study()` reports the six endpoint families
  separately and calls a privacy band usable only when every pre-registered
  gate passes and no stopping rule fired. Rare-event rates are gated on exact
  Clopper-Pearson bounds recomputed from their counts, non-inferiority uses a
  paired document bootstrap of the candidate-minus-reference difference with a
  registered seed, and the candidate bands of each paired gate are adjusted
  with Holm's step-down procedure (#3212).
- Add the experimental private-training artifact guard
  `openmed.training.private_artifact_guard`. `audit_private_artifact` walks
  JSON, JSONL and text artifacts against a closed schema catalog built from
  the private-training schemas plus update-compatibility and evidence-bundle
  envelopes, and reports client or site identifiers, patient counts, local
  metrics, examples, tensors, gradients, tokens, paths, endpoints, credentials,
  free text, unknown nested payloads, oversized collections and schema-version
  drift as codes, redacted JSON pointers, record ordinals, text offsets and
  artifact digests only. Unreadable, oversized, binary, malformed, too deep
  and uncataloged artifacts fail closed (#3013).
- Register the private-training schema catalog in a public schema contract
  registry (`openmed.core.schemas.contract_registry`) with owner
  `private-learning`, declared and semver versions and stability `stable`
  (`experimental` for the v2 schedule, contribution floor and round-manifest
  schemas added in v4.2, which are cataloged in
  `EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS` outside the stable render),
  and as stored-record families in the record migration registry. The
  released `urn:openmed:training:` ids and `render_private_training_schemas()`
  output are unchanged, and a stable or experimental builder without a
  registration fails the agreement check (#5312).
- Build signed private-round evidence on the canonical receipt contract: each
  round is one `PolicyReceipt` (`private_learning.round_evidence`) whose six
  evidence entries are digest-kind `EvidenceRef` values, `PrivateRoundEvidence`
  is a read-only view over it, and verification keeps the key rotation,
  revocation and manifest checks with the same reason codes (#5310).
- Emit signed evidence for private training rounds in
  `openmed.compliance.assurance.private_round_evidence`: one record binds
  digest-only items for the round manifest, client quorum, privacy account,
  aggregate commitment, test results and final checkpoint, is signed with
  HMAC-SHA256 using a caller-supplied `KeyProvider` key, and verifies offline
  with rotation, retired and revoked keys and a wrong manifest digest
  reported as stable reason codes (#2875).
- Separate tag readiness from GA in the private-learning release gate: the
  `v4.2` catalog drops the items that shipped in v3.2, sealed site evaluation,
  the protocol profile and the DP utility study are GA-only items targeted at
  `7.0`, and separate `tag_decision` and `ga_decision` keep an `experimental`
  stability label while any GA item is open. The exit gates (chaos suite,
  forbidden-data audit, and the fixed-point encoding, Renyi accountant
  composition (#5313), noise sampling and metadata-parser property tests)
  block the tag and can never be moved; omitting or moving a GA item fails
  with a stable reason code (#5306).
- Reference private-learning release-gate evidence through digest-kind
  `EvidenceRef` values: the packet decision is a signed `PolicyReceipt` bound
  to the manifest and evaluated commits and the packet is a view over it;
  `packet_to_json` / `packet_from_json` store and strictly parse packets, and
  `upgrade_manifest_v1` converts v1 manifests (#5311).
- Project private-learning receipts onto the canonical `PolicyReceipt`
  envelope in `openmed.compliance.assurance.private_learning_receipts`:
  `FederatedRoundStatus` and `FederatedMetricEnvelope` map to value-free
  receipts that reference the record and its aggregates through digest-kind
  `EvidenceRef` values, and a conformance check fails on any `*Receipt` class
  in `openmed.training.federated` or `openmed.compliance.governance` without a
  projection (#5309).
- Add the canonical value-free `PolicyReceipt` envelope and `EvidenceRef`
  record in `openmed.core.schemas`, with Draft 2020-12 schemas registered as
  `policy_receipt` and `evidence_ref`: RFC 8785 canonical bytes and digests,
  HMAC-SHA256 signing and offline verification with a caller-supplied key and
  stable reason codes, value-free validation errors, and a projection registry
  that bespoke receipt classes register with (refs #5309, #5310, #5311).
- Add a `federated` profile to `scripts/install/smoke_check.py` that installs
  the built wheel and sdist with only `[federated]`, then runs an offline,
  metadata-only probe: it builds a synthetic round lifecycle, schedule, status
  and aggregate metric envelope and validates each against
  `openmed.training.private_training_schemas.build_schema`, and fails with the
  stable reason `training_framework_present` when `torch`, `transformers` or
  `flwr` resolves. A `training_framework_present` control plants an empty
  `torch` stand-in in a disposable environment and must be rejected (#5316).
- Add an experimental `openmed[federated]` install extra for the
  private-learning surface. It installs only `cryptography` (for signed
  transfers, site identity and authenticated pairwise masks) and no training
  framework, Flower or model weights; local adapter training stacks it with
  `hf` as `openmed[federated,hf]`. `openmed doctor` now reports a `federated`
  check that warns with an install hint when `cryptography` is not importable
  (#5307).
- Added a private-learning stability page that states the experimental level,
  names the sealed-evaluation, threat-model and DP utility study GA criteria
  with their v7.0 tracking issues, separates the stable v2.3-v3.1 metadata
  contracts from the experimental modules, and records the non-claims that keep
  the label independent of the version tag (#5319).
- Add an optional Flower strategy bridge and `flower` marker extra that validate every fit result against the trusted update policy, schema fingerprint and tensor digest before aggregation, failing the round closed, plus a client wrapper that refuses unclipped or non-allowlisted updates (#3877).
- Evaluate the private-learning release definition of done in `openmed.eval.suites.private_learning_release`, the single private-learning release gate, into one signed, offline-verifiable packet with `v3.3` and `v4.2` catalogs, independent non-compensable item results, stable reason codes and moved-work rationale checks; a ready packet never grants release authority (#3852).
- Generate deterministic, value-free private-learning threat reports that map a closed federated or synthetic-data deployment declaration to update-inversion, poisoning, collusion, membership, memorization, retention, transport, replay, and metric-disclosure findings with OpenMed control references and no certification claims (#2879).
- Maintain a privacy-safe federated contribution ledger with keyed participant pseudonyms, per-field selective disclosure, and offline continuity verification with stable reason codes (#2874).
- Checkpoint composed federated privacy-accountant state as versioned, HMAC-sealed, hash-chained canonical JSON; restore only compatible monotonic histories checked by the budget-migration verifier, retain uncertain round spend until reconciled, and fence concurrent writers by generation compare-and-swap (#3687).
- Add poisoning-resistant federated adapter aggregation with deterministic
  coordinate-wise trimmed mean and median-norm clipped mean strategies, strict
  adapter compatibility checks, a declared suspected-adversary bound that fails
  closed below `2f + 1` updates, stable reason codes and aggregate-only
  diagnostics with banded norm quantiles and digests (#2832).
- Add dropout-aware distributed discrete Gaussian noise shares for secure
  aggregation, calibrated to the recovery threshold with exact CSPRNG sampling,
  a below-quorum abort, a modulus wraparound check and a value-free mechanism
  record (#3860).
- Add a federated weighting-sensitivity guard that derives exact client-level
  sensitivity from clip norm, capped band weights and a fixed denominator,
  rejects count-proportional weights, exact count inputs, floors above the cap,
  realized-sum normalization and under-calibrated mechanisms with stable reason
  codes, and emits a value-free receipt binding the weighting-policy, mechanism
  and accountant digests. See
  [federated weighting sensitivity](docs/training/federated-weighting-sensitivity.md).
- Add patient-level DP-SGD for single-site adapter fine-tuning in
  `openmed.training.patient_dp_sgd`. The framework-neutral step Poisson-samples
  patients with an injected CSPRNG, clips each patient's mean note gradient,
  adds Gaussian noise scaled to the clip norm and normalizes by the expected
  batch size. It refuses fixed-size or shuffled batches under an amplification
  claim, missing noise, reused or deterministic operational randomness, and a
  note-level unit when patient keys exist. It binds an injected accountant
  through its inputs and adds an optional lazy torch adapter. See
  [Patient-level DP-SGD](docs/training/patient-dp-sgd.md).
- Add a fail-closed federated client round runner that verifies a round,
  declines on manifest drift, capability, data-use or budget refusals before
  training, binds each round to one sealed update digest, resends
  byte-identical bytes on retry and refuses submission after hold, abort or
  deadline. All ports are injected and status records are value-free. See
  [federated client runner](docs/training/federated-client-runner.md)
  (#3846).
- Charge privacy budget for private hyperparameter and checkpoint selection.
  `openmed.risk.private_selection.TuningLedger` records every candidate,
  including abandoned ones, with mechanism parameters, a lineage digest and a
  banded outcome, and charges the composition of all trials plus every private
  selection evaluation (best-of-k, early stopping, checkpoint or round
  selection) by default. Declared random-stopping schemes draw the trial count
  with an injected CSPRNG and apply the Liu and Talwar (2019) and Papernot and
  Steinke (2022) private-selection bounds; fixed trial counts are refused.
  Promotion evidence citing only the selected trial is refused. Records hold
  no metric values, seeds or site identities (#3853).
- Select federated round participants by secret Poisson sampling with an
  injected OS random source and exact integer inclusion, and emit a sampling
  declaration for privacy accounting. Fixed-size, availability-driven and
  operator-chosen rosters, seeded test selection and rounds whose ledger or
  status records disclose participation are accounted at `q = 1` with stable
  reason codes; accountant inputs whose rate differs from the declaration are
  rejected. Records carry only rates, a population band and a keyed roster
  commitment, never pseudonyms, rosters or seeds (#3848).
- Added deterministic federated server optimizers that apply aggregated adapter
  deltas through declared server SGD, heavy-ball or Nesterov momentum, FedAdagrad,
  FedAdam, and FedYogi rules, with canonical hyperparameter codes, versioned
  integrity-checked state checkpoints, digest-only lineage records, and
  post-processing privacy accounting (#3876).
- Aggregate federated LoRA updates in the low-rank product space with a
  versioned paired-factor descriptor, round-declared frozen-A, product-space or
  reject modes, exact digest-ordered summation and deterministic truncated
  re-factorization. Naive per-factor averaging, unpaired factors, rank and
  scaling mismatches fail closed with stable reason codes; evidence records only
  the mode, rank, residual band and digests (#3847).
- Require site approval of a byte-stable, value-free egress report before a
  federated update is submitted. Reports carry only parameter names, shapes,
  element counts, clipping and noise codes, privacy-spend bands and digests;
  approvals bind the report, sealed update and round digests to an expiry,
  and the guard refuses mismatched, unverified or expired approvals with
  stable reason codes (#3874).
- Add per-format quantized-deployment recall-delta evidence for private model
  candidates. Each declared INT8 or INT4 format is judged separately against
  the full-precision merge with the existing quant-delta limits, the base
  precision used during training is recorded, and a quantized training base
  deployed at another precision fails with `base_precision_incompatible`
  unless an explicit compatibility declaration applies. Results bind the
  candidate, base, format and harness digests and contain no text or spans
  (#3859).
- Added content-free per-site label coverage declarations for federated
  training, validated against a coordinator-owned round label schema with a
  guideline-version digest and text form; a framework-neutral BIO loss-mask
  builder that removes each site's unannotated labels from the negative class;
  a coordinator gate that blocks rounds where a critical direct-identifier
  label has no annotating site; and band-only coverage evidence with stable
  reason codes (#3851).
- Added compromised site key holds for federated training. A signed incident
  record resolves accepted updates inside the exposure window through injected
  identity, commitment and lineage ports, holds the affected rounds and every
  descendant checkpoint, refuses their promotion, classifies remediation, and
  requires signed operator authority to lift a hold. Reports and audit records
  are digest-only (#3861).
- Verify a signed, consistent round roster before releasing secure-aggregation
  shares: canonical roster commitments, threshold co-signatures through
  injected signers, an operator-attested peer floor and a per-round client
  guard that aborts on equivocation and refuses double mask reveals (#3854).
- Purge per-client update payloads, masked inputs, share material, local caches
  and resume checkpoints through `deletion_plan` once a federated round commits,
  a client submits or a round aborts. Round policies declare retention classes,
  commitments and evidence are preserved, finalization and evidence emission
  wait for mandatory purges, restarts resume idempotently, and receipts carry
  only digests and counts (#3858).
- Commit patient-level federated site holdout splits before training with
  keyed patient assignment, reused holdout-commitment primitives and a
  digest-and-count-band-only export. The training port refuses batches with
  committed holdout members, and a digest-only ledger refuses re-commitment
  without a recorded rotation and invalidates evaluation evidence citing a
  different or rotated-out commitment (#3857).
- Bind declared federated `update_digest` values to a versioned canonical
  tensor encoding: name-sorted entries with fixed name, dtype and shape
  headers, contiguous little-endian payloads and exact lengths, hashed with
  domain-separated SHA-256. Admission verifies the digest alongside the schema
  fingerprint before aggregation and rejects padding, trailing bytes, metadata
  sections, unsorted or duplicate entries and dtype or length mismatches with
  stable, value-free reason codes (#3850).
- Pool per-label federated evaluation counts through an injected secure-sum
  port and release precision and recall with Wilson intervals only as
  federated metric envelopes. Below-quorum and out-of-bound contributions fail
  closed with stable codes, small label slices are suppressed, and
  direct-identifier labels are reported in a separate, non-compensable
  partition; no per-site counts or metrics reach the coordinator (#3856).
- Render versioned differential-privacy and federation disclosures in
  artifact-backed model cards, with byte-stable Markdown and JSON. DP claims
  require a privacy unit, delta and accountant evidence whose digest matches
  the disclosed epsilon; federated models without DP state that no formal
  differential-privacy guarantee applies. Cards carry only codes, bands and
  digests, and cards without a disclosure are unchanged (#3872).
- Add federated round-contract floors for local examples, local steps and
  effective batch size, with stricter defaults when no DP mechanism is declared
  and an explicit policy field required to lower a floor. A client guard refuses
  to seal updates below the floors and a coordinator check rejects declared
  bands below them; records carry only power-of-two bands, digests and reason
  codes, never exact local counts (#3873).
- Add exact discrete Laplace and discrete Gaussian samplers that use only
  integer and `Fraction` arithmetic, with integer count, histogram and
  aggregate-ledger releases built on them. Add grid-snapped real-valued
  releases that charge the documented adjusted epsilon. Operational sampling
  uses `secrets`; seeded draws require `DPRandomSource.for_testing`. Spend
  records now name their sampler, so ledgers built by `release_aggregate`
  gain a `sampler` entry and a different digest; direct `spend()` records are
  unchanged. Existing float helpers and their outputs are otherwise unchanged
  (#3875).
- Tolerate bounded clock skew between federated sites and the coordinator with
  a v2 round schedule that declares `max_clock_skew_seconds` (0 to 900). Sites
  start a phase only inside the skew-shrunk window, and the coordinator admits
  arrivals by receipt time only, with stable reason codes. Admission evidence
  is ordered by coordinator sequence and carries no site timestamps or clock
  offsets; v1 schedules parse and serialize unchanged (#3878).
- Add `openmed eval sealed`, an offline CLI binding that runs an injected
  sealed-evaluation service on a signed candidate and writes only the
  aggregate result envelope (#3879).
- Add an offline private-learning metadata self-check library and CLI with
  independently checked synthetic contracts and sanitized reports (#3057).
- Simulate exact-quota non-IID synthetic federation partitions with recorded skews, seeds and achieved statistics (#2833).
- Validate digest-addressed federated checkpoint ancestry with typed stages, cycle checks and content-free deterministic exports (#2835).
- Declare exact bounded site weighting with caps, floors, protected-slice gates and uniform/volume counterfactual reports (#2834).
- Verify signed bounded offline round and return transfers with independent code, model and update-policy allowlists (#2837).
- Validate version-bound federation charters with retained amendments, anonymous round gates and controlled hold reasons (#2871).
- Check anonymous federated-round quorum, recovery, dropout and aggregation
  group relationships with bounded arithmetic and stable pre-enrollment
  accept, review or reject metadata (#3098).
- Generate bounded deterministic synthetic federation metadata fixtures with named corruption controls (#3102).
- Added value-free telemetry for federated round phases: closed phase, status,
  and reason-code vocabularies, banded update counts that refuse exact releases
  below the minimum group size, and a federated phase-latency histogram on the
  no-PHI exporter (#3883).
- Add property-based contract tests for the experimental Renyi accountant in
  `tests/unit/training/federated/test_rdp_accountant_properties.py`: Hypothesis
  strategies over bounded sampling rates, noise multipliers, round counts,
  orders and delta targets check that adding a round never lowers epsilon,
  composition is order-independent, a smaller delta never lowers epsilon, full
  participation matches the unsampled bound, outputs stay finite and an
  over-budget projected round is always refused, under a fixed no-deadline
  profile with pinned regression seeds and a negative control that drops the
  last round. A full-domain property keeps every accepted round finite and
  between zero and the unsampled Gaussian bound (#5313).
- Added an experimental round-aware Renyi privacy accountant
  (`openmed.training.federated.rdp_accountant`) that composes per-round
  sampling, clipping and noise mechanics into canonical epsilon/delta reports,
  rejects duplicate or out-of-range rounds, and blocks a federated round before
  it can exceed the federation policy (#2826).
- Added deterministic client-update clipping that scales dense adapter deltas to
  a trusted global or per-layer L2 norm bound, with a policy allowlist, frozen
  reason codes, content-free reports and canonical policy fingerprints (#2825).
- Added immutable, versioned privacy budget policy contracts with bounded
  numeric fields, closed accountant/composition/scope/exhaustion enums, and
  value-free rejection reports (#3096).
- Added an experimental capability-compatibility preflight
  (`openmed.training.federated_compatibility`) that compares a round's
  `FederatedRoundRequirement` with the v4.2 `FederatedClientCapabilities`
  envelope and returns a value-free compatible / review-required /
  incompatible report with field-level reason codes; extra client
  capabilities are informational findings, and the requirement's digest is
  bound by the round manifest's `capability_requirements_digest` and checked
  with `verify_round_requirement()` (#2982).
- Added a bounded, content-free federated update batch preflight that reuses the
  per-envelope update contract, groups accepted schemas, suppresses groups below
  the shared federated floor, withholds update digests unless disclosure is
  explicitly permitted, and renders byte-stable JSON reports with offline golden
  tests (#3056).
- Added differential-privacy budget summaries that aggregate already-validated
  consumption metadata by model family and composition method, with a
  configurable minimum-cell floor, bucketized epsilon counts and byte-stable
  JSON/Markdown rendering, plus offline golden tests (#3097).
- Export a deterministic Draft 2020-12 JSON Schema for the committed
  synthetic-release `EpsilonPolicy` budget ceilings in
  `openmed.risk.privacy_budget_schema`, with finite numeric bounds, closed
  composition and schema-version fields, and offline drift tests (#3615).
- Added an experimental Draft 2020-12 JSON Schema export for `DPBudgetPolicy`
  records (`openmed.training.dp_budget_schema`): closed, every field
  required, finite bounds that also refuse NaN, closed
  accountant/composition/scope/exhaustion enums, per-round bounds only with a
  round cap, byte-stable output that resolves locally, and drift tests
  against the runtime validator (#3121).
- Mark the private-learning API experimental: `openmed.utils.stability` adds
  `OpenMedExperimentalWarning` and an `@experimental(feature=..., since=...,
  ga_target=...)` decorator for functions and classes (both also exported from
  `openmed.utils`) that records read-only `__openmed_stability__` metadata and
  warns once per feature per process, naming the feature and GA target but no
  argument values. The new `openmed.training.federated` and
  `openmed.compliance.governance` packages declare the module-level
  `private_learning` marker with GA target 7.0, a structural test requires it
  in every module under them, `openmed.training` exports
  `PRIVATE_LEARNING_STABILITY`, and the API deprecation policy and SemVer pages
  define the experimental level. Importing OpenMed or either package does not
  warn, and the released `openmed/training/federated_*.py` contracts stay
  stable (#5305).
- Integrate the experimental v4.2 private-learning pieces: PolicyReceipt
  projections for the site budget, metric disclosure, adapter materialization,
  aggregate inclusion and exclusion, DP noise share and contribution ledger
  receipts (epsilon and delta bound only by digest); experimental catalog
  schemas for the site/coordinator wire records (capability envelopes,
  protocol profiles, secure-aggregation and dropout-recovery messages,
  aggregate commitments and receipts, fixed-point codecs, identity records
  and credentials, transport envelopes, label coverage and holdout evidence);
  one canonical stdlib-only `candidate_digest` used by promotion, adapter
  materialization and Hub publication; `RobustAggregationFunction` for the
  contribution verifier; Renyi accountant adapters for the site budget,
  metric disclosure and accountant checkpoint ports; a coordinator accounting
  port backed by a durable accountant checkpoint and a purge-gated promotion
  port; roster-checked dropout recovery; `SiteHoldoutSplit.sealed_holdout()`
  for sealed site evaluation; and an `openmed training round run-client`
  service that holds the sealed update unless `--allow-egress` is given
  (#4252).

### Changed

- `scripts/release/check_public_api.py` now tracks experimental members: it captures `openmed.training.federated` and `openmed.compliance.governance` with their exporting submodules, reads the module-level `__openmed_stability__` declaration and `@experimental` decorators from source with `ast`, records `"stability": "experimental"` on those members in the baseline, and lists their changes under a separate "Experimental changes" heading that never fails the run. Changes to stable members still fail, the released `openmed/training/federated_*.py` contracts stay stable, and re-marking a baselined stable member experimental fails unless the new `experimental_reclassifications` table of `public_api_allowlist.json` names it (#5308).
- Tighten the experimental v4.2 private-learning integration: distributed DP
  shares use the exact discrete Gaussian sampler by default and the noise
  headroom follows its subgaussian tail bound at beta = 2**-64; fixed-point
  stochastic rounding is exactly unbiased with an integer source; one
  `FederatedDpPlacement` enum serves the mechanism check and the DP
  mechanism; `FederatedClippingAttestation.from_clipping_reports()` attests
  the whole-update clipping bound; central Poisson noise needs the secret
  participant sampling declaration before amplification is credited; the
  local trainer sends the canonical OMFU update encoding and lists noise left
  to a later placement under `deferred_mechanisms`; the Hub publication gate
  verifies promotion decisions with a required `promotion_authority` and
  refuses unsigned, foreign-signed, self-built and tampered decisions; the
  promotion gate holds a candidate whose DP evidence is not eligible; the
  contribution verifier's protocol and input are renamed
  `FederatedAggregationFunction` and `FederatedSiteContribution`, the
  mechanism check offers only implemented aggregation rules, and the secure
  aggregate's clipping-bound check allows a declared DP noise margin; the
  private artifact guard also carries the experimental artifact schemas; the
  metric disclosure start-up check reconciles composing accountants by their
  charges; and charter amendments can no longer reopen a terminated
  federation (#4252).

### Fixed

- Keep the `hf`, `mlx`, `onnx-runtime` and `edge-sbc` extras on `tokenizers`
  0.x. tokenizers 1.0 removed the encoding, padding and truncation methods
  that ONNX inference, zero-shot export and the GLiClass decision loader
  call, so a fresh `openmed[onnx-runtime]` install could not load an ONNX
  model.
- Return the typed metadata errors for federated round and schedule JSON that is
  deeply nested or carries an oversized integer literal, instead of leaking
  `RecursionError` and the interpreter's integer digit limit (#3880).
- Refuse NaN budget bounds in the committed `EpsilonPolicy` JSON Schema,
  which plain numeric bounds accepted (#3615).

## [4.1.0] - 2026-12-06

This release brings shared task packs to the native kits, a local ONNX catalog
to the web SDK, and one capability descriptor to REST, GraphQL, gRPC, MCP and
the CLI. The new contract gate compares runtime results on 22 shared fixtures.
The web offset reporter remains pending while [#5825](https://github.com/maziyarpanahi/openmed/issues/5825)
tracks Unicode offset differences. See the [upgrade guide](docs/migration/4.0-to-4.1.md)
for changes affecting existing clients.

The SDK retains the 4.0 model pins. Both clinical summary backends still
lack adjudicated citation evidence on the synthetic suite. The MLX run
also missed generation and fact-retention thresholds. The
[summary evidence](docs/eval-harness.md#clinical-summary-release-evidence)
remains a separate qualification check.

### Added

- Add synthetic cross-runtime date-shift vectors for the patient-keyed and
  seeded offset helpers, covering non-ASCII patient keys, raw-byte secrets,
  seeds beyond 64 bits, and leap-day, month-end and year-boundary shifted
  dates, with a Python test that recomputes every vector and reports
  mismatches by vector id only (#5413).
- Export synthetic clinical assertion vectors (`tests/fixtures/parity/clinical_assertion_v1.json`) and the English ConText cue table (`context_cues_en_v1.json`) from the Python `assert_context` pipeline, with recorded sentence offsets, `reference_gap` codes for the missing conditional axis and the `and`/`or` negation-scope breaks, and `scripts/parity/export_context_cues.py --check` (#5448).
- Ship a typed ONNX model catalog in the `openmed` web package under the `openmed/catalog` subpath: `listModels()` filters the bundled permissive ONNX rows by format, tier, parameter count, language and license with the Android catalog semantics, `getModel()` looks one up by repo id, and `scripts/web/build_web_catalog.py --check` keeps the generated rows in step with `models.jsonl` (#5384).
- Add an offline example that signs a synthetic de-identification audit report,
  verifies a received copy and shows verification failing after one span offset
  changes; the key comes from `OPENMED_AUDIT_KEY` or is generated and is never
  printed (#5424).
- Document the shared parity fixtures in `tests/fixtures/parity/`: each
  fixture's version, its Python, Swift and Android consumers, the workflow
  path filters that run them and how to add a synthetic case, with a test that
  every fixture has a README row (#5425).
- Load the per-span audit event schema as `audit_event` and list schema-name
  aliases with `schema_aliases()`; `audit` keeps working and
  `load_all_schemas()` and the fingerprint snapshot are unchanged (#5390).
- Add an EU evidence index page to the Compliance docs that links the existing
  DPIA, DPA, GDPR DSAR export, EU AI Act model-card field, and ISO 27701
  evidence pages, says what each is for and what it is not, and states that it
  is an index and not legal advice (#5427).
- Check the built wheel and sdist metadata against `pyproject.toml`
  (`Requires-Python`, Python classifiers, `License-Expression` and shipped
  `License-File` entries) and run `twine check --strict` in the CI build job.
  The license metadata now uses the PEP 639 SPDX form (#5400).
- Document which optional extras install on Python 3.14 on Linux and macOS,
  with the date and commands used (#5426).
- Add a PII task pack to the openmed web package: `piiPack.resolve()` returns the pack's web candidates in the Python resolver's order from the bundled task pack manifest joined with the web ONNX catalog, and `piiPack.load()` loads the first available candidate through the ONNX loader from local files only unless `allowRemoteModels: true`, failing with a coded `TaskPackError` instead of fetching (#5406).
- Declare portable PII, clinical-entity and medication task packs in one generated manifest (`openmed/core/data/task_packs.json`) with a JSON Schema, an offline `scripts/manifest/build_task_packs.py --check` generator and a download-free `openmed.core.task_packs.resolve(pack_id, runtime)`; the medication pack carries an extraction-only notice (#5379).
- Add a `MedicationPack` to the Android OpenMedKit that runs a prepared PharmaDetect model and returns `MedicationMention` values (`CHEMICAL` label, Unicode scalar offsets, confidence, source model id) with the pack's extraction-only notice on every result; it has no dose, interaction or action field and triggers no follow-up action (#5405).
- Add a `PiiPack` to the Android OpenMedKit that resolves PII candidates from the bundled `task_packs.json`, prepares one from the cache or, only with `allowDownload`, a download, and runs `extract`/`deidentify` with typed fail-closed results and an opt-in local-recognizer fallback labelled by detector (#5383).
- Add a `ClinicalEntityPack` to the Android OpenMedKit that runs a prepared DiseaseDetect model and returns `ClinicalEntity` values (category, Unicode scalar offsets, confidence, source model id) only for labels that map to the pack's canonical labels, with shared synthetic vectors in `tests/fixtures/parity/clinical_entity_pack_v1.json` (#5404).
- Add ConText assertion axes (negation, uncertainty, temporality, experiencer) to Android `ClinicalEntityPack` results through a Kotlin port of the English `assert_context` path (`ClinicalContext`) with a bundled byte-identical cue table; it reproduces every case in `tests/fixtures/parity/clinical_assertion_v1.json`, including the recorded `and`/`or` negation-scope gaps, and returns no assertion with an `unsupported_language` reason for non-English input (#5450).
- Add `MedicationPack` to OpenMedKit Swift: it resolves the `medication` task pack's Apple candidates from the bundled manifest, prepares one with explicit download consent, and returns `MedicationMention` values (scalar offsets, normalized `CHEMICAL` label, confidence, source model id) with the pack's extraction-only notice attached to every result; no result carries dosing, interaction or action fields (#5402).
- Add `PIIPack` to OpenMedKit Swift: it resolves the `pii` task pack's Apple candidates from a bundled byte-identical `task_packs.json`, prepares the best cached one (downloading only with `allowDownload: true`), skips MLX candidates on the iOS Simulator with a typed `unsupportedOnSimulator` result, and returns offset-only spans and policy de-identification with the pack's review notice (#5380).
- Add `ClinicalEntityPack` to OpenMedKit Swift: it resolves the `clinical_entity` task pack's Apple candidates from the bundled manifest, prepares one with explicit download consent, runs `analyzeText`, and returns `ClinicalEntity` values with a category from the pack's canonical labels, Unicode scalar offsets, confidence and source model id, dropping labels outside the pack (#5381).
- Return advisory assertion status (negation, uncertainty, temporality, experiencer) on OpenMedKit Swift `ClinicalEntityPack` spans through `OpenMedClinicalContext`, a port of Python's English `assert_context` path that reads a bundled byte-identical copy of the shared cue table, reproduces `tests/fixtures/parity/clinical_assertion_v1.json` including its recorded `and`/`or` negation-scope gaps, and returns no assertion with `unsupportedLanguage` for non-English input (#5449).
- Pin OpenMedKit Swift downloads of catalog entries to a commit: `OpenMedModelStore.downloadMLXModel(entry:)` recomputes the reproducibility hash from the Hub model info and refuses a mismatch before writing any file, fetches every file from the resolved commit sha, caches the snapshot under that sha, records it in the ready marker (`cachedMLXModelRevisionSHA`), and reuses a verified snapshot offline (#5378).
- Bundle an `OpenMedModelCatalog` in OpenMedKit Swift, generated from `models.jsonl` by `scripts/swift/build_swift_catalog.py` with the Android row format, filter semantics and license allowlist but Apple MLX/Core ML formats only, so apps discover models offline by format, tier, size, language and license; a `--check` mode fails CI when the resource is stale (#5375).
- Define shared model-catalog filter vectors in `tests/fixtures/parity/catalog_filters_v1.json` (synthetic rows, queries, expected repo ids and lookups covering format equality, mixed-case tokens, null tier, null parameter count and null license), run them against the Android `ModelCatalog` in `CatalogFilterParityTest`, and document the filter rules in the Swift-Kotlin parity guide (#5407).
- Extend schema fingerprint drift detection to every bundled `*.schema.json` file: `scripts/release/check_schema_fingerprints.py --check` compares them with the committed `scripts/release/schema_fingerprints.json`, reads integer, semver and label versions, and fails on a removed field without a version bump, a removed schema or a schema without an entry (#5332).
- Generate the TypeScript contract types for the eight core JSON Schemas (span, entity, action, audit event, attestation, relation, code, provenance) into `js/openmedkit-web/src/generated/contract-types.ts` with `scripts/codegen/emit_ts_types.py`; the web package exports the `OpenMedContract*` types, takes `CANONICAL_LABELS`, `POLICY_LABELS` and `SPAN_ACTIONS` from the schema (adding the missing `SENSITIVE_ATTRIBUTE` policy label), type-checks its `OpenMedSpan` against the generated span type, and CI fails when the generated file drifts from the schemas (#5356).
- Generate Swift `Codable, Equatable, Sendable` contract types (`OpenMedContractSpan`, `OpenMedContractEntity`, `OpenMedContractAction`, `OpenMedContractAuditEvent`, `OpenMedContractDataResidencyAttestation`, `OpenMedContractRelation`, `OpenMedContractCode`, `OpenMedContractProvenance`, their nested records and enums, and `OpenMedContractJSONValue`) from the core JSON Schemas into `OpenMedKit/Generated/ContractTypes.swift` with `scripts/codegen/emit_swift_types.py`; decoding fails closed on missing keys, undeclared keys, unknown enum values and wrong constants without echoing values, and CI fails when the file drifts (#5357).
- Generate Kotlin contract types for the core JSON Schemas into the new `com.openmed.openmedkit.contract` package with `scripts/codegen/emit_kotlin_types.py`: `OpenMedContract*` data classes and enums with `fromJson`/`toJson` on kotlinx `JsonObject` and no serialization plugin, where missing, undeclared, mistyped or unknown values fail closed with a value-free `OpenMedContractException`; CI fails when the file drifts (#5358).
- Register the clinical review packet, review packet mapping, decision result and DP budget snapshot migrators in the stored-record migration registry, with a synthetic before/after fixture pair for every edge and the budget normalisation marked lossy (#5393).
- Add `openmed migrate records <dir> --dry-run`, which runs every `.json` and `.jsonl` record under a directory through its registered migration chain in memory and prints only counts per schema id, version and outcome (`current`, `migratable`, `lossy`, `no_path`, `invalid`), with bounded walks and symlinks that leave the directory counted as invalid (#5394).
- Add `openmed migrate check <file>`, a read-only dry run that identifies one stored JSON record's schema id and version, runs its registered migration chain in memory, and prints only the field paths, versions, counts and digests, with a usage exit code when no path exists (#5364).
- Add a release gate that fails when a packaged JSON Schema version bump since the last release tag has neither a registered record migration chain nor a `no_record_migration` exemption with a reason, and when a registered migrator names a missing fixture pair (#5363).
- Add `openmed.core.record_migrations`, a registry of stored-record migrators keyed by schema id and version that resolves unique chains, refuses duplicate, cyclic and ambiguous edges, and reports only the field paths a migration adds, moves, changes or drops (#5362).
- Serve the canonical, value-free capability descriptor (backends, surfaces, served
  models, schema versions, policy profiles and a digest) at `GET /v1/capabilities`,
  built by `openmed.core.capabilities.capability_descriptor()` and typed in OpenAPI
  by the bundled descriptor schema (#5343).
- Add a GraphQL `capabilities` query that returns the canonical capability descriptor,
  digest included, behind the same `models:read` scope as `GET /v1/capabilities` (#5344).
- Add a `GetCapabilities` RPC to `OpenMedService` that returns the canonical capability
  descriptor as typed fields with its digest, authorized like `GET /v1/capabilities` (#5345).
- Add `openmed capabilities`, which prints the canonical capability descriptor and digest
  in a stable order, or as the standard `--json` envelope, and always exits 0 (#5346).
- Expose the canonical capability descriptor, digest included, as the MCP resource
  `openmed://capabilities` (#5347).
- Admit `openmed.multimodal.apple.v1` evidence packets in the Android OpenMedKit with the same canonical-form, digest, size, float-hex and refusal rules as Python and Swift, typed visual, transcript and clock projections, and the shared `AssetManifest` and `ProviderResultEnvelope` types, checked against every case in the shared fixture (#5369).
- Commit API Extractor reports of the `openmed` web package's public declarations under `js/openmedkit-web/api/`, one per `exports` entry; `npm run api:check` fails in CI when the declarations differ from the reviewed baseline and `npm run api:update` refreshes it (#5361).
- Publish every packaged JSON Schema whose `$id` is on `openmed.life` at its `$id` URL on the docs site, byte-identical to the packaged file, with `schemas/index.json` listing every packaged schema once (`$id`, `schema_version`, sha256, source path); off-host `$id`s fail staging and `openmed.dev` ids are listed as unpublished (#5334).
- Load the portable SDK configuration in the openmed web package: `parseSdkConfig()` and `validateSdkConfig()` check a document against the shared vectors with the same ordered, value-free issue codes as Python, and `toLoadModelOptions()` / `toExtractPiiOptions()` map it onto the existing option types, with `local_only` (default `true`) becoming `localFilesOnly: true, allowRemoteModels: false` (#5389).
- Define the portable SDK configuration subset (`local_only`, `model_id`, `model_revision`, `confidence_threshold`, `policy_profile`, `onnx_variant`) as `sdk_config.schema.json` with a fail-closed Python validator, `OpenMedConfig.to_sdk_config()`, a Swift/Kotlin/TypeScript spelling map and shared value-free vectors in `tests/fixtures/parity/sdk_config_v1.json` (#5342).
- Load the portable SDK configuration in the Android OpenMedKit: `OpenMedSdkConfig.parse`/`validate` read the six portable keys with the shared bounds, defaults and ordered value-free issue codes, `OpenMed(backend, config)` applies the configured confidence threshold, and `ModelDownloader(cache, config)` fails closed before any network call when `local_only` is true (the portable default) and pins `model_revision` for `model_id`; the existing constructors are unchanged (#5388).
- Load the portable SDK configuration in OpenMedKit Swift: `OpenMedSDKConfig` decodes `sdk_config.schema.json` documents strictly with the shared ordered issue codes, reading strict RFC 8259 JSON in which the last value of a repeated key wins, as in Python, Kotlin and the web kit, and `OpenMed(backend:config:)` and `OpenMed.load(backend:config:)` map it onto the existing initializers with `allowNetworkAccess = !localOnly`, so the default `local_only: true` makes no network request; every `sdk_config_v1.json` vector passes (#5387).
- Port the streaming speech data contract to the Android OpenMedKit: `SpeechTokenTiming`, `SpeechRecognition` and `SpeechEngineProvenance` validate token order, millisecond bounds, `confidence_ppm` and provenance like Swift and Python, refuse with both the Swift code and the Python category, and are checked against the shared speech fixture (#5371).
- Add `family`, `task` and `canonical_labels` to the bundled Android model catalog, expose them as optional `ModelCatalogEntry.family`, `task` and `canonicalLabels` (older assets still load), and add a `family` predicate to `ModelCatalog.filter`, keeping the previous constructor, `copy` and `filter` signatures binary-compatible (#5422).
- Add `LegacyRootedError`, a compatibility root that lets existing builtin-based exceptions join `OpenMedError` with unchanged `args`, `str()`, MRO and transport mapping, plus a shrink-only gate for unrooted public exceptions (#5365).
- List, measure and delete OpenMedKit Swift cached models through `OpenMedModelStore.listCachedModels`, `totalCacheSizeBytes` and `deleteModel`: the ready marker goes first so an interrupted delete is never reported ready, and symlinked or escaping cache paths are refused with a path-free error (#5376).
- Define one session lifecycle vocabulary (`openmed.session.lifecycle.v1`: `open`, `cancelling`, `finalized`, `cancelled`, `failed`, `closed`) with `session_lifecycle.schema.json`, a `lifecycle_state` projection and `check_lifecycle_transition()` on the Python runtime and streaming ASR sessions, a documented mapping from each existing enum and shared vectors in `tests/fixtures/parity/session_lifecycle_v1.json`; existing state values and reports are unchanged (#5354).
- Report OpenMedKit Swift speech session states in the shared lifecycle vocabulary: `SpeechSessionState.lifecycleState` maps `finished` to `finalized`, `StreamingSpeechSession.lifecycleState` and `snapshot().lifecycleState` keep the first terminal state, `checkLifecycleTransition(to:)` throws `OpenMedSessionLifecycleError` with the shared reason code, and `SessionLifecycleParityTests` replays `session_lifecycle_v1.json`; native raw values and errors are unchanged (#5355).
- Generate the environment-variable reference page `docs/configuration/environment-variables.md` from the settings schema with `scripts/docs/render_settings_reference.py`, grouped by section with type, default, bounds, secret flag and owning module; secrets render as "secret, no default" and the docs publication tests run its `--check` drift mode (#5339).
- Declare every `OPENMED_SERVICE_*` setting the service reads, plus the core `OpenMedConfig` environment variables, in a sectioned Draft 2020-12 `openmed/core/settings.schema.json` with type, default, bounds, secret flag and owning module, covered by the schema fingerprint snapshot and an AST scan of service environment reads; `openmed.core.settings_registry` returns the declarations without reading the environment (#5337).
- Fail tests when code under `openmed/` reads an `OPENMED_*` environment variable, or carries an `OPENMED_*` identifier, that `settings.schema.json` does not declare; failures name the variable and its `path:line` only, runtime-built names need a reasoned allowlist entry, and the seeded allowlist for not-yet-declared sections only shrinks (#5340).
- Declare the MCP, OpenHIM, Journey, evaluation-dataset, integration, runtime and release-evidence settings in `settings.schema.json`, with dataset paths marked user-supplied and without defaults, and list `OPENMED_*` constants that only look like settings in `x-excluded-identifiers` with a reason; the undeclared-read allowlist is now empty (#5386).
- Report value-free configuration provenance for every declared service setting with `resolve_service_configuration()`: each `OPENMED_SERVICE_*` setting gets a `default`, `environment` or `secret_file` source class and a conflict category, secrets report presence only, and the report is identical for reordered environment snapshots (#5341).
- Admit `openmed.multimodal.apple.v1` evidence packets in the `openmed` web package from the `openmed/multimodal` subpath: strict canonical parsing, the 64 KiB limit, WebCrypto SHA-256 evidence and clock-result digests, the shared refusal codes and typed, frozen asset, visual, transcript, provider and clock projections that keep values above 2^53 as `bigint`; validated against every case of the shared `multimodal_contract_v1.json` fixture (#5370).
- Publish `audit_report.schema.json`, a JSON Schema for the signed de-identification `AuditReport` with closed span, context, detector and signature objects (raw-text keys, negative offsets and unknown signature algorithms fail), a `load_audit_report_schema()` loader and an entry in the schema fingerprint snapshot (#5348).
- Document how OpenMed evidence maps to EHDS (Regulation (EU) 2025/327) secondary-use concepts, with article citations, the Article 105 application dates, and what OpenMed is not: a health data access body, a secure processing environment or a permit issuer (#5408).
- Add `scripts/release/schema_release_diff.py`, which compares every packaged JSON Schema with the last `v*` release tag straight from Git, classifies it as added, removed, compatible, version bump or breaking, and fails the release gates on breaks or removals that lack a reviewed allowlist entry with a reason and target version (#5333).
- Report byte progress and support cancellation for OpenMedKit Swift model downloads: `OpenMedModelStore.startMLXModelDownload` returns an `OpenMedModelDownloadTask` with a value-free `progress` stream and `cancel()`, files stream through a delegate-based `URLSessionDownloadTask`, and cancelling removes the files the download wrote without writing the ready marker (#5377).
- Publish the TypeScript REST client `@openmed/rest-client` from the tag-driven release workflow: a `rest-client-verify` job checks the version, lockfile install, npm audit, build, tests and tarball on every release, and a `rest-client-publish` job uploads with npm provenance through OIDC trusted publishing only from tags or recovery dispatches and only once the `REST_CLIENT_NPM_TRUSTED_PUBLISHER` repository variable is `configured`, skipping an already-published version only after a gitHead, SHA-1 and content-digest match; the PyPI and `openmed` npm jobs are unchanged (#5360).
- Commit a normalized `.d.ts` API baseline for the TypeScript REST client at `clients/typescript/api/rest-client.api.d.ts`, covering every emitted declaration file including the generated Journey workflow types; `npm run api:check` fails when an exported name or a request or response field type changes without `npm run api:update`, and a new CI job runs it with the client's typecheck, build and offline tests (#5392).
- Map OpenMed evidence to every Annex IV technical-documentation section of the AI Act (Regulation (EU) 2024/1689), with the owner of each remainder, the consolidated Article 113 application dates and a checked-on date (#5409).
- Port the streaming speech contract to the `openmed` web package under the `openmed/speech` subpath: token timings, recognition results, partial hypotheses, finalized segments and engine provenance with the Swift and Python bounds, code-point text lengths, coded `SpeechContractError`s that name the field but never the value, and text kept out of JSON, strings and inspection; checked against the shared `speech_contract_v1.json` fixture (#5372).
- Export receipt verification vectors for the Swift, Kotlin and web verifiers: `tests/fixtures/parity/receipt_verification_v1.json` records the canonical payload bytes, expected `repro_hash`, expected HMAC and verdict for synthetic `AuditReport`s signed with published test-only HMAC material, covering tampering, an unknown algorithm, legacy span order, non-ASCII keys and float encodings, with a byte-stable generator in `scripts/parity/generate_receipt_vectors.py` (#5349).
- Verify signed audit reports in the Android OpenMedKit: `ReceiptVerifier` reproduces Python canonical JSON (code-point member order, ASCII escaping, Python float formatting), checks `repro_hash` and HMAC-SHA256 with platform crypto and a constant-time compare, accepts the legacy stored span order, and returns a sealed `ReceiptVerification` with the `valid`, `hash_mismatch`, `signature_mismatch`, `unsupported_algorithm` and `malformed` codes, replayed against `receipt_verification_v1.json` (#5351).
- Verify Python-signed audit reports in the openmed web package: `verifyAuditReport(json, key)` recomputes the `repro_hash` with a canonical encoder that matches Python (code-point key order, `\uXXXX` escaping, Python float formatting), checks the HMAC-SHA256 signature with `crypto.subtle.verify`, accepts the legacy span order, and returns `{ result, reason, spanOrder }` with the native verifiers' reason codes; every shared receipt vector passes byte for byte (#5352).
- Verify Python-signed audit reports in OpenMedKit Swift: `OpenMedReceiptVerifier` recomputes `repro_hash` and the HMAC-SHA256 signature offline with a Python-compatible canonical JSON encoder (code-point key order, `\uXXXX` escapes, Python `repr` floats), accepts the legacy stored span order, compares in constant time with CryptoKit, refuses other algorithms and returns value-free reason codes (`valid`, `hash_mismatch`, `signature_mismatch`, `unsupported_algorithm`, `malformed`) checked against every shared vector (#5350).
- Generate the protobuf `OpenMedSpan` message from `span.schema.json` with
  `scripts/codegen/span_proto.py`, keep wire numbers stable through a committed field map
  that reserves removed fields, and run its `--check` mode in `make grpc-proto-check` (#5335).
- Define OpenMed de-identification terms against GDPR Article 4(5) and Recital 26, EDPB Guidelines 01/2025 on Pseudonymisation and Court of Justice case law, mapping every policy action and `deidentify()` method, plus k-anonymity and differential-privacy outputs, to its default GDPR category and the evidence an anonymisation claim would need (#5410).
- Emit value-free `openmed.model.lifecycle.v1` events (`requested`, `fetching`, `verified`, `integrity_failed`, `ready`, `activated`, `rolled_back`, `evicted`, `failed`) from `prefetch_model` and `ModelCachePolicy` through an injectable `lifecycle_sink` whose default records nothing, with `model_lifecycle_event.schema.json`, activation and rollback hooks, a `reason` code on `DownloadIntegrityError`, and ordered vectors in `tests/fixtures/parity/model_lifecycle_v1.json` (#5353).
- Report byte progress and shared lifecycle events from the Android `ModelDownloader`: a new constructor takes a `ModelLifecycleSink` (value-free `openmed.model.lifecycle.v1` bodies: `requested`, per-file `fetching`/`verified`/`integrity_failed`, `ready`, `failed` with a reason code) and a `ModelDownloadProgressListener` (monotonic per-file byte progress ending at the file size), a file that fails its size or digest check is fetched once more as in Python, `ModelDownloadStatus.lifecycleEvent` maps the legacy statuses, and `ModelDownloadLogger` is unchanged (#5391).
- Download Core ML token-classification snapshots through `OpenMedModelStore.downloadCoreMLModel`: the store reads `openmed-coreml.json` and the package's provenance inventory, confines every declared path, compiles the `.mlpackage` into the cache only after every file has downloaded (keeping the source package), and reports `missing`, `partial` or `ready` until the label map and tokenizer are present (#5401).
- Add CPython 3.14 to the supported interpreters: the `Programming Language :: Python :: 3.14` classifier, all three operating systems in the full `sdk-compatibility` matrix, and the newest-interpreter pull-request slots; `docs/testing.md` states which extras the lane covers (#5373).
- Add CPython 3.15 to the supported interpreters: the `Programming Language :: Python :: 3.15` classifier, all three operating systems in the full `sdk-compatibility` matrix, and the newest-interpreter pull-request slots. Dependencies that publish no 3.15 wheels at their 3.11-3.14 versions get 3.15-only lower bounds, so only the 3.15 resolution moves (including `pandas` 3, `pyarrow` 26 and `duckdb` 2). `opencc` (`dev`, `zh`), `grpcio-tools` (`dev`), `apache-beam`, `nncf` and `scispacy` are excluded on 3.15, as documented in `docs/testing.md` (#5374).
- Add an `OpenMedIntents` Swift library product with an on-device "Redact Text with OpenMed" App Intent (`RedactTextIntent`, `OpenMedIntentsPackage`) that redacts with an already cached model, never downloads or opens the app, logs nothing about its input, and returns only the redacted text (#5382).
- Add an on-device `PIISummaryIntent` that returns per-label identifier counts with the redacted text and never the detected values or offsets, register both OpenMed intents as App Shortcuts in the Swift demo app, and document the App Intents boundary in `docs/runtimes/apple-app-intents.md` (#5403).
- Add an experimental, core-only `free-threading-smoke` CI job and `scripts/release/free_threading_smoke.py`. On free-threaded CPython 3.14t the script reports GIL re-enablement at import and fails on a crash or on concurrent `safety_sweep()` results that differ from the single-threaded baseline (#5399).
- Throw coded errors from the openmed web package: `OpenMedError` (an `Error`) carries the portable registry code in `errorCode` at every former plain `Error` site, `PortablePolicyError` and `OpenMedOfflineError` extend it and keep their reason codes in `code`, messages are unchanged and value-free, and the web runs every required scenario in `error_codes_v1.json` (#5368).
- Publish cross-runtime error-code vectors (`tests/fixtures/parity/error_codes_v1.json`): every portable code with its HTTP status, CLI exit code and retryable flag, plus offline scenarios marked per runtime, with a Python test that runs the Python scenarios (#5331).
- Run the shared error-code vectors in the Android OpenMedKit: Kotlin failures expose the portable registry code as `errorCode` through `OpenMedCodedError` next to their unchanged reason codes (`PolicyProfileException`, `InferenceError`, the downloader exceptions, `ArtifactAcquisitionResult`, and the new `OpenMedArgumentException`, still an `IllegalArgumentException`, for invalid `OpenMedSpan` fields and an empty `hashSalt`), and `ErrorCodeParityTest` runs every required Kotlin scenario offline (#5367).
- Run the shared error-code vectors in OpenMedKit Swift: `PolicyError`, `OpenMedModelStoreError`, `OpenMedTokenizerError`, `OpenMedMLXRuntimeError` and MLX artifact load failures conform to the new `OpenMedCodedError` protocol and expose the portable `openMedErrorCode` next to their unchanged reason codes, and `ErrorCodeParityTests` runs every required Swift scenario in `error_codes_v1.json` (#5366).
- Add the shared error-code registry (`openmed/core/error_codes.json`, loader `openmed.core.error_registry`): every stable code with its Python classes, REST, gRPC, GraphQL, MCP and CLI mappings, retryable flag and recorded cross-surface divergences, checked against each surface's real tables, plus generated Swift, Kotlin and TypeScript enums for the portable codes (#5331).
- Port patient-keyed date-shift offsets to the Android OpenMedKit: `DateShift.stableOffset`, `stableOffsetFromSeed` (any-size seeds) and ISO `shift` match Python `openmed.core.date_shift` on every vector in `date_shift_v1.json`, with JDK crypto only and value-free errors (#5416).
- Port patient-keyed date-shift offsets to the openmed web package: `stableDateShiftOffset()`, `stableDateShiftOffsetFromSeed()` and `shiftIsoDate()` match `openmed.core.date_shift` on every shared vector, with WebCrypto hashing, `BigInt` reduction, UTC proleptic-Gregorian date arithmetic and value-free `DateShiftError` codes (#5417).
- Port patient-keyed date-shift offsets to OpenMedKit Swift: `OpenMedDateShift.stableOffset(patientKey:secret:maxDays:)` and `stableOffset(seed:maxDays:)` (plus `seedDecimal:` for seeds beyond `Int`) match `openmed.core.date_shift` with CryptoKit and a byte-wise modulo, `shift(isoDate:byDays:)` shifts `YYYY-MM-DD` dates in the proleptic Gregorian calendar, invalid input throws value-free `OpenMedDateShiftError` codes, and `DateShiftParityTests` replays every `date_shift_v1.json` vector (#5414).
- Add the portable identifier validator subset to the Android OpenMedKit: `PiiValidators` gains IBAN, Aadhaar, UK NHS number, Dutch BSN, Spanish DNI, French NIR, Chinese resident ID and Canadian SIN checks that match the Python references on every vector in `identifier_validators_v1.json`, next to the existing SSN, Luhn, NPI and US phone validators (#5420).
- Add the portable identifier validator subset to the openmed web package on the `openmed/validators` subpath: Luhn, SSN, NPI, IBAN, Canadian SIN, UK NHS number, Aadhaar, Chinese resident ID, Dutch BSN, French NIR and Spanish DNI ports that match the Python references on every shared vector, never throw, and leave the main entry's bundle unchanged (#5421).
- Add the portable identifier validator subset to OpenMedKit Swift: `OpenMedIdentifierValidators` ports the Luhn, SSN, NPI, IBAN, Aadhaar, UK NHS, Dutch BSN, Spanish DNI, French NIR, Chinese resident ID and Canadian SIN validators from Python, returns value-free `Bool` verdicts, and `IdentifierValidatorParityTests` matches every `identifier_validators_v1.json` vector; detection patterns are unchanged (#5419).
- Add runnable Go client examples for `New`, `Deidentify`, `DeidentifyStream`
  and `AsAPIError` that run against an in-process test server with synthetic
  responses and are checked by `go test` (#5428).
- Add the cross-runtime contract gate: one manifest that pins every shared parity fixture's digest, version and case groups and declares which of Python, Swift, Kotlin and web must pass it (with reasons for `not_applicable` cells), a value-free per-runtime result schema, and `scripts/release/contract_gate.py` with `verify` and `run-python` (#5326).
- Add one blocking `Contract gate` CI check: `contract_gate.py aggregate` applies the manifest's required-runtime matrix to every runtime's result file and fails on a missing, failed or digest-mismatched cell of an active reporter, and the new `contract-gate.yml` workflow publishes a value-free summary table (fixture, runtime, state and counts, with `not_applicable` reasons and pending reporters) as the job summary and an artifact (#5330).
- Write contract-gate result files from the Android parity tests: a `ContractGateRule` JUnit rule in every Kotlin consumer records per-case outcomes and the digest of the fixture bytes it loaded into a value-free `kotlin.json` when `-PopenmedContractGateResultsDir` is set, the manifest marks the Kotlin reporter active, and the `Contract gate` workflow uploads `contract-gate-result-kotlin` (#5328).
- Add the web contract-gate reporter: `npm --prefix js/openmedkit-web run contract-gate` checks every web-required parity fixture case against the web package and writes a schema-valid, value-free `web.json`; the `web-results` job uploads it to the gate, which shows the web package's current `offset_contract` failures (no grapheme snapping, UTF-16 offsets) as failed cases with reason codes. The web reporter stays pending, so those failures do not block the gate until the web offset fix tracked in #5825 (#5329).
- Write contract-gate result files from the OpenMedKit Swift parity tests: a `ContractGateReporter` XCTest helper records the digest of each fixture the tests read and per-case outcomes as value-free case ids and reason codes, `scripts/release/contract_gate_swift.py` runs the Swift consumers and checks `swift.json`, the Swift reporter is active in the manifest, and the `Contract gate` workflow gains a macOS `swift-results` job (#5327).
- Register the twelve parity fixtures that v4.1 added (catalog filters, clinical assertion and cues, clinical entity pack, date shift, error codes, identifier validators, model lifecycle and reproducibility hash, receipt verification, SDK config and session lifecycle) with the contract gate, report them from the Python, Swift and Kotlin consumers and the web reporter, and skip directory `README.md` files under the gate roots (#5836).

### Changed

- Root every public `openmed.multimodal` exception under `OpenMedError` through `LegacyRootedError`; builtin bases, `args`, `str()`, pickling and transport mapping are unchanged, and each class gains a stable `code` (#5395).
- Root every public `openmed.clinical` and `openmed.interop` exception under `OpenMedError` through `LegacyRootedError`; builtin bases, `args`, `str()`, pickling and transport mapping are unchanged, and each class gains a stable `code` (#5396).
- Root every public `openmed.service`, `openmed.structured` and `openmed.agent` exception under `OpenMedError` through `LegacyRootedError`; builtin bases, `args`, `str()`, pickling, and REST, MCP and agent error envelopes are unchanged, and each class gains a stable `code` (#5397).
- The TypeScript REST client `@openmed/rest-client` is now a publishable package: it is no longer private, tracks the `openmed` release version (checked by the release preflight and `tests/unit/test_publish_workflow_version.py`), declares its Apache-2.0 license, repository, Node.js 20 engine, ESM `exports` map and public provenance `publishConfig`, ships a lockfile, and packs only `dist/`, `README.md` and `LICENSE` (#5359).
- Generate the canonical fields of the GraphQL `OpenMedSpan` type from `span.schema.json`
  and check the Strawberry type against the schema; `label` and `text` are now deprecated in
  the SDL in favour of `canonicalLabel` and `textHash`, with unchanged values (#5336).
- Three Python failures now carry a stable error code. They keep their builtin base and message: an empty `hmac_secret` raises `ConfigurationError` (a `ValueError`), invalid `OpenMedSpan` offsets raise `InputError` (a `ValueError`), and a model missing from the cache in offline mode raises `OfflineModelUnavailableError`, an `OfflineModeError` that is also a `ModelLoadError`. They also gain the taxonomy's extra builtin bases (`TypeError`; `KeyError` for `ConfigurationError`; `ImportError` and `ValueError` for the offline error), and REST, MCP and agent error envelopes now report their taxonomy codes (REST `400 configuration_error`/`input_error` instead of `400 bad_request`, and `503 model_load_error` instead of a generic 500 for the offline miss) (#5331).
- Android OpenMedKit `PiiValidators.validateSSN`, `validateLuhn`, `validateNPI` and `validatePhoneUS` no longer accept non-ASCII digits. Like their Python references they read only the ASCII digits 0-9, so an Arabic-Indic or fullwidth number that passed in OpenMedKit Android 4.0 is now rejected (#5420).

### Fixed

- Generate explicit Python field declarations for the GraphQL span type so
  static API tools can inspect its fields and constructor-facing class name.
  The exported GraphQL schema and field deprecations are unchanged.
- Update the web SDK API documentation tool's matcher to address the npm
  advisories that blocked its release build.
- Raise the filelock floor to 4.3.3 in the affected Python extras, universal
  lock and container builds, and require semver 3.1.3 or later in the Prefect
  extra to clear the release dependency audit.
- Require Ray 2.57.0 or later in the optional `ray` extra to address
  CVE-2026-126195.
- Refresh the repository-backed claims and website exception reviews used
  by the documentation build.

- Make the Android `ModelIntegrity.reproducibilityHash` match Python and Swift byte for byte: escape every character outside printable ASCII as `\uXXXX` like Python's `json.dumps` and sort siblings by code point. Hashes change only for repository ids or file names outside printable ASCII. Move the shared vectors to `tests/fixtures/parity/model_repro_hash_v1.json`, add non-ASCII repository-id and supplementary-character ordering vectors, and recompute every vector in Python and Kotlin (#5398).

## [4.0.0] - 2026-11-25

OpenMed 4.0 adds recoverable service jobs and a common way to verify model bundles across OpenMedKit runtimes. This is a major upgrade for service operators and native app developers. Review the deployment, key management, and API changes below before moving from 3.3.

### Service deployment and recovery

Async de-identification jobs can resume from checkpoints after a restart. Clients can send an `Idempotency-Key` when retrying job submissions and FHIR bulk or SMART ingestion starts. Workers acquire expiring leases, and terminal jobs record their webhook intent with their final checkpoint. If an input is damaged or cannot be authenticated, the job can enter `quarantined`. Treat that status as pending operator action. Drain in-flight 3.3 jobs before upgrading because older in-flight records cannot resume under the new format. [Async jobs](https://github.com/maziyarpanahi/openmed/blob/master/docs/serving/async-jobs.md)

The production profile checks authentication, storage, outbound access, and replica configuration. Remote gRPC binds require TLS. PostgreSQL Journey stores require certificate and hostname verification in production. GraphQL clients must use POST. Move version probes from `/health` to the authenticated `/service/metadata` endpoint. Operators can rehearse schema migrations, back up and restore encrypted service state, and inspect or plan recovery before applying it. [Security profile](https://github.com/maziyarpanahi/openmed/blob/master/docs/serving/security-profile.md) · [Recovery CLI](https://github.com/maziyarpanahi/openmed/blob/master/docs/cli/service-recovery.md)

### Portable inference and document redaction

Signed bundle manifests bind model assets, tokenizer inputs, and optional decision calibration profiles. Mobile and browser runtimes can verify assets before loading them. Swift and Android document intake share evidence coordinates for reviewing redactions before an explicit export. The browser kit adds cancellable workers with bounded queues. Packaged-consumer tests exercise native SDKs and bridges outside the source checkout.

Platform coverage varies by model family, runtime, and device. The frozen matrix identifies the Python reference contract and Apple Silicon macOS Swift cells with supporting CI evidence. Android, browser, and bridge users should check their specific combination. Physical-device qualification and signed release evidence are recorded separately. [OpenMedKit support matrix](https://github.com/maziyarpanahi/openmed/blob/master/docs/openmedkit-support-matrix.md)

### Upgrade from 3.3

| If you use | Action for 4.0 |
| --- | --- |
| Python | Use Python 3.11.5 or newer. Update imports that previously came from service implementation modules. Supply a signing key when running relation or federated leakage evaluations. Load biomedical NER corpora from pinned, script-free data or a local export. |
| Decisions API | Send either the OpenMed or OpenAI-compatible request shape to `/v1/decisions`. For OpenMed requests with local media, declare schema `1.2.0` or omit the version. Existing text-only 1.0 and 1.1 requests retain their result version. |
| Swift | Bundle tokenizer assets locally or opt into acquisition with an explicit tokenizer pin. Update switches over policy and model-loading errors to use the documented codes or asset roles. |
| Android | Supply a secret provider for keyed hashing. Add `openmedkit-mlkit` if using ML Kit OCR, pass an OCR adapter explicitly to document intake, and rebuild consumers against the new API. |

The migration guide includes replacement imports, Swift case changes, and Kotlin and Java signatures. The changelog also covers model-cache invalidation, stable Maple response error codes, and synthetic gait fixtures. [3.3-to-4.0 migration guide](https://github.com/maziyarpanahi/openmed/blob/master/docs/migration/3.3-to-4.0.md)

### Installation after publication

| Surface | Coordinate |
| --- | --- |
| Python | `pip install "openmed==4.0.0"` |
| JavaScript | `npm install openmed@4.0.0` |
| Swift Package Manager | `.package(url: "https://github.com/maziyarpanahi/openmed.git", from: "4.0.0")` |
| Android / JitPack | `com.github.maziyarpanahi:openmed:v4.0.0` |
| Service image | `ghcr.io/maziyarpanahi/openmed:v4.0.0` |

This candidate concerns the library and SDKs. Clinical use requires independent validation for the intended population, device, and workflow, with qualified human review.

### Added

- Add a standard-library synthetic side-view walker fixture for pose and gait
  tests: seeded joint sequences with heel-strike, toe-off, cadence, step-time and
  double-support truth, asymmetry, far-leg occlusion, joint jitter and a
  second walker, plus seven curated scenarios with literature-grounded
  parameters and pinned digests. The truth is checked against the generated
  contact geometry and an independent pelvis-relative event detector (#4760).
- Added a body-signal model license provenance page listing code, weight and
  training-data licenses, intended use and check dates for candidate pose,
  audio, sleep and chest X-ray models, and marking models with unstated weight
  licenses as user-supplied only (#4759).
- Added versioned JSON Schemas for the async job record, the terminal webhook
  payload, and the REST error envelope, registered in the bundled schema
  fingerprint snapshot, with drift tests that fail when a required field is
  removed or an undeclared field appears (#3925).
- Give `MapleResponseError` a stable `code` attribute drawn from the closed set
  `MAPLE_RESPONSE_ERROR_CODES` (for example `invalid_json`, `invalid_span`,
  `label_not_allowed`), so callers can branch on why a Maple response was
  rejected without parsing the message. Messages and parsing behaviour are
  unchanged, and unknown codes fall back to `invalid_response` (#5086).
- Run bounded ASGI resource-recovery soak profiles with independent residue and stuck-worker failure controls (#3705).
- Standard gRPC health Check/Watch statuses tied to explicit runtime preload and terminal drain notification (#3917).
- Reload REST API-key and JWT verifier generations atomically with validation, bounded overlap, revocation and generation-pinned decisions (#3699).
- Recheck authorization for queued service work and long-lived streams: bind work to an authorization epoch, revalidate before protected output, resume, effects and declared checkpoints, and stop or quarantine with honest effect reconciliation (#3700).
- Add post-restore authorization reconciliation that opens a new recovery epoch, burns pre-restore approval nonces, rechecks recorded authority against current status, and holds or requires fresh review instead of reviving spent or revoked authority (#3707).
- Add fail-closed required audit for declared service operations: durable intent/commit receipts on the action ledger, denied or reconcile-required outcomes when audit storage fails, and exactly-once reconciliation that never re-runs a committed effect (#3708).
- Declare the v3.4 reference deployment, supported transports with their security posture, replica modes, durable components with recovery objectives, and unsupported deployments in a schema-validated file with a matching docs page (#3919).
- Add a local `openmed service-recovery` operator CLI with read-only inspect, plan and verify commands and explicit apply commands that bind single-use approvals to the exact plan, active generation and state digest (#3703).
- Add validated service security-policy generations: complete non-secret limit, authorization-policy and egress candidates activate atomically or are rejected with controlled findings, in-flight work stays pinned to one generation, and emergency tighten-only reloads apply at declared checkpoints (#3704).
- Add service incident runbooks for leaked API keys, JWKS or webhook secrets, compromised client certificates, full disks and damaged job or Journey stores, with source-checked settings, commands and reason codes (#3926).
- Make async `/jobs` work durable: workers claim jobs with expiring leases whose epoch fences every store write, coalesced checkpoints with chained output digests are the resume points, and the terminal state commits together with the final checkpoint and the webhook intent. Retryable failures back off within a bounded budget, poison or damaged work is quarantined until an authorized `DeidentifyJobQueue.replay()`, and a startup and periodic reconcile reclaims expired leases, resumes queued work, re-drives undelivered webhooks through the bounded dispatcher and fails corrupt recovery state closed. `POST /jobs` honours `Idempotency-Key` like the FHIR bulk starts, with keyed, owner-scoped digests (#3574).

### Changed

- Async jobs can now be `quarantined` (non-terminal, waiting for an operator replay), including jobs whose input fails authentication or is damaged, which used to end `failed`; transient document errors retry the job with backoff instead of failing the document; with encrypted payloads, a drain or shutdown leaves unfinished jobs checkpointed and `queued` for the next start instead of `cancelled`; and in-flight job records written before durable recovery fail closed at startup with `legacy_job_not_resumable`. Treat `quarantined` as pending operator action and call `replay()` or `cancel()` (#3574).
- The GraphQL endpoint now executes operations over `POST` only, keeps the
  GraphiQL IDE behind the explicit `OPENMED_PROFILE=dev` development profile,
  and returns `Cache-Control: no-store`, `Pragma: no-cache` and
  `Referrer-Policy: no-referrer` on every `/graphql` response (#3544).

### Fixed

- Key opt-in result-cache entries on the model revision and a model generation
  counter, and clear the cache when a registry promotion, pointer flip or
  rollback changes the served weights, so a model that keeps its name no longer
  returns the previous weights' cached results (#4538).
- Reject challengers that omit a critical recall measurement or a gate the
  champion passed, preserving the missing-axis reason across signed comparison
  record round trips (#4544).
- Package the Android NDK r28c `libc++_shared.so` in the OpenMedKit AAR for
  `arm64-v8a`, `armeabi-v7a`, `x86` and `x86_64`. DJL's `libdjl_tokenizer.so`
  links against it and no dependency ships it, so the tokenizer failed to load
  on devices unless the host app happened to ship the runtime. The NDK is
  pinned through `android.ndkVersion`; apps that already ship
  `libc++_shared.so` need `packaging.jniLibs.pickFirsts += "**/libc++_shared.so"`.
- Keep exact container runtime packages available through a signed Debian
  snapshot, and recover release image SBOMs by verifying and scanning the
  published image's immutable digest.
- Require patched Soup Sieve for optional HTML/document dependencies and
  Python 3.11.5 or newer, matching its supported Python patch level.
- Require OpenTelemetry API 1.45.2 or newer to reject oversized trace context
  headers before parsing.
- Restored the Transformers.js runtime environment exactly after concurrent
  model loads, so overlapping local and remote loads no longer leave
  `allowLocalModels` or `allowRemoteModels` behind on the shared module object
  (#3953).
- Stop rewriting the local async job store after every document. Progress is
  saved in coalesced checkpoints (at most 100 per job, at least 1 second
  apart) while status changes and terminal results are saved immediately, so
  bytes written grow linearly with job size. Failed writes roll back only the
  affected record and still leave the previous store and no temporary file
  (#3904).
- Release the model reference when a streaming de-identification response
  times out or the client disconnects mid-window. Cleanup no longer fails with
  `generator already executing`; a still-running window keeps the reference
  until it returns, then its output is discarded and the timeout or
  cancellation is recorded as the request outcome (#3901).
- Deliver async job webhooks on a bounded background executor so failing
  receivers no longer hold job workers for hours. Delivery is recorded as
  `pending` until it settles, capped by a server-side wall-time ceiling, and
  backoff waits are cancelled on shutdown, which settles unfinished deliveries
  as `abandoned` within a drain bound. `webhook_delivery` now stores only
  controlled error codes, attempt counts and status codes (#3899).
- Key service throttles by trusted proxy hops: `X-Forwarded-For` is honored only
  from `OPENMED_SERVICE_TRUSTED_PROXIES` peers and resolved to the rightmost
  untrusted address within `OPENMED_SERVICE_TRUSTED_PROXY_HOPS`, so rotated
  leftmost values no longer bypass rate or authentication-failure limits.
  Without trusted proxies the header is ignored and the direct peer is used.
  The authentication-failure limiter shares this resolution by default. Bound
  limiter state with `OPENMED_SERVICE_THROTTLE_MAX_TRACKED_KEYS`, evicting only
  fully refilled buckets and idle semaphores and falling back to a shared
  overflow bucket; Helm exposes the new settings (#3900).
- Enforce the declared JSON depth, node and longest-string limits on REST and
  GraphQL request bodies with a streaming structural pre-scan in the shared
  request-limit middleware. Violations return `json_structure_exceeded` with
  only the limit category and ceiling before JSON decoding, Pydantic validation
  or the route handler runs; `/cohort/resolve` documents a 250,000-value
  ceiling for concept hierarchies (#3906).
- Require verified PostgreSQL TLS for Journey stores in the production
  profile. `PostgresJourneyStore.connect` and `openmed-journey` accept an
  operator CA bundle and optional client certificate and key
  (`sslrootcert`/`sslcert`/`sslkey`, `OPENMED_JOURNEY_POSTGRES_SSL*`), build a
  verify-full context with host-name checks, and refuse plaintext or
  non-verifying DSNs with `postgres_tls_required` before opening a socket.
  Plaintext now needs an explicit `OPENMED_PROFILE=dev` or `test`; the Compose
  bundle and Helm chart mount the CA bundle, and a value-free transport posture
  is exported for deployment self-checks (#3915).
- Reuse and explicitly dispose package-owned web inference pipelines. Release
  settled and pending ONNX Runtime Web cached sessions once, draining active
  native runs and preserving caller pipeline ownership (#3935).

### Security

- **Breaking:** evaluation reports no longer fall back to signing keys
  published in the source, which let anyone forge a signature that verifies.
  `run_relation_suite`, `run_suite(suite="relations")` and
  `run_federated_leakage_eval` need `signing_key` or
  `OPENMED_RELATION_SCORECARD_KEY` / `OPENMED_FEDERATED_EVAL_KEY`. Without
  one, they raise `ValueError` before any fixture or detector runs. Treat
  reports signed with the old built-in keys as unsigned.
- **Breaking (Android):** `DeidentifyEngine` no longer keys `HASH`
  replacements or span digests with the published
  `openmed-android-deidentify-v1` salt. Hashing is keyed through an
  `OpenMedSecretProvider` such as `AndroidKeystoreSecretProvider`, so the key
  never sits in app memory. An engine built without a provider omits span
  digests and refuses `HASH` with `OpenMedSecretException`. Pass
  `LEGACY_PUBLIC_HASH_SALT` with `HashKeyPolicy.ALLOW_LEGACY_PUBLIC_SALT` only
  to reproduce digests made before 4.0.
- **Breaking:** the public biomedical NER corpus loaders never run dataset
  code from a repository. JNLPBA, Species-800 and BC2GM load Parquet files
  pinned to a commit through the packaged `parquet` builder. BC5CDR and NCBI
  Disease are published only as loading scripts, which `datasets` 4 and later
  already refuse, so they need a local export. `BiomedicalNerSource` drops
  `trust_remote_code` and gains `revision` and `data_dir`.
- Bound inbound `X-Request-ID` values to `^[A-Za-z0-9_.:-]{1,128}$` in the REST
  service. Oversized, non-ASCII or separator-bearing ids are replaced with a
  random UUID before they reach response headers, error envelopes, access logs
  or spans. The privacy proxy, privacy gateway and filters, and `OpenMedClient`
  now share the one grammar in `openmed.service.request_id` (#3913).
- Apply the shared trusted-host allowlist (loopback by default), opt-in API-key
  or JWT auth and operational request-byte bound to the local privacy proxy
  before any body parsing. Bound message count, total text characters and
  streaming duration before redaction or transport calls, with controlled
  `privacy_proxy_limit_exceeded` and `privacy_proxy_timeout` codes; refusals
  carry no message text, placeholders or mappings (#3898).
- Reject revoked REST mTLS client certificates from operator-supplied local CRL
  files. CRL signatures are verified against the configured CA bundle at
  startup, revocation and `nextUpdate` freshness (with a configurable grace
  period) are checked per request before principal mapping, and invalid or
  stale CRLs fail closed outside the `dev` and `test` profiles. Errors and logs
  use only `client_certificate_revoked`, `crl_stale` and `crl_invalid`, never
  subjects, SANs, serial numbers or file paths (#3922).
- Hide REST discovery surfaces from unauthenticated production callers. Swagger
  UI, ReDoc and the live `/openapi.json` are served only in the `dev` profile;
  `OPENMED_SERVICE_OPENAPI_ENABLED=true` serves only `/openapi.json` behind
  authentication elsewhere. Outside `dev`, `/health` returns status and service
  name only, and version and profile move to the authenticated
  `GET /service/metadata` route. The reference launcher no longer sends a
  `server` header (#3911).
- Add opt-in inbound HMAC signature enforcement for configured REST route
  templates. Checks run after body limits and before routing, load the secret
  from a file, fail closed at startup on bad settings and return value-free
  `401` codes (`signature_missing`, `signature_invalid`, `signature_stale`,
  `signature_replayed`); replay protection is per process (#3924).
- Send `Cache-Control: no-store`, `Pragma: no-cache`,
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`,
  `X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors 'none'`
  on every non-probe REST response, including NDJSON streams and error
  envelopes for unhandled exceptions. Probe routes are unchanged, the
  generated API documents declare `Cache-Control: no-cache`, and headers
  already set, such as on `/graphql`, are never duplicated (#3912).

## [3.3.0] - 2026-11-08

See the [3.3.0 release notes](docs/release/v3.3.0.md) and [3.2-to-3.3 migration guide](docs/migration/3.2-to-3.3.md).

### Fixed

- Save evaluator rollout state and champion pointers atomically (#4949).
- Probe the application readiness endpoint on loopback in the Docker Compose health check (#4662).
- Normalize line endings before checking the OpenPHI-Vision fixture catalog digest, so the bundled fixtures load from Windows and Unix checkouts.
- Keep synthetic federated example snapshots comparable across Windows and Unix checkouts.

- Return HTTP 415 for missing, repeated, or unsupported content types on the local privacy proxy's chat routes before reading the request body (#5185).

- Discover nested public multimodal packages in the API compatibility gate,
  require committed baseline coverage, and document baseline updates for new
  packages. Private packages and unavailable optional shims are skipped
  without loading their runtimes during discovery (#3844).

### Added

- Add value-free configuration provenance to the CLI (#5472), a reviewer disagreement schema (#5473), and an offline Node.js de-identification example (#5474).
- Ship privacy manifests with OpenMedKit and its extension products, declare the scan demo's user-defaults access, and check Swift sources for undeclared required-reason APIs in CI (#3946, #4248).
- Localize OpenMedKit share-extension controls, messages, policy names, and accessibility labels in English, Chinese, and Hindi. Update fonts and picker rows when Dynamic Type changes, preserve the selected policy, and keep controls and the scrollable text preview usable at accessibility sizes (#3955, #4229).
- Add a metadata-only federated round walkthrough (#4130) and enforce native Tauri checks when relevant (#4129).

- Add a runnable TypeScript REST client example that de-identifies a note
  with an injected `fetch` and handles `OpenMedApiError` by its code, with
  offline stubbed-fetch tests (#5429).

- Document multimodal dependency licenses through the existing offline inventory,
  with separate guidance for the Tesseract binary and TCIA collection terms (#257).

- Add an optional pinned Core ML English speech adapter for OpenMedKit, with bounded PCM ownership, incremental hypotheses, acoustic timing, explicit compute refusals and cancellation that fences late results (#3823).

- Session-scoped opaque voice embedding handles in Python and OpenMedKit, with
  same-session similarity, value-free evidence, retention erasure callbacks and
  buffer destruction on pause, withdrawal, cancellation and finalization.
  Serialization, persistence and cross-session comparison are refused (#3818).

- Export, validate, and import fixed, reviewed ambient notes as a bounded FHIR R4 document in Python and OpenMedKit. Bind confirmation to the reviewed digest and preserve evidence and speaker references, freshness checks, correction holds, and counts-only conversion-loss reports (#3837).

- Add a reusable local OpenMedKit review view for visual conflicts, handwriting and uncertain speakers, with explicit revision-bound decisions and stale or missing source holds (#3681).

- Add experimental Android mirrors of multimodal asset manifests, profile references, preflight findings, abstention records, and provider result envelopes, with strict content-free parsing and shared Python/Kotlin fixtures for v1 records and v1.1 waveform manifests (#3843, #3814).

- Mirror bounded multimodal asset, visual, transcript, clock and provider contracts in OpenMedKit, with strict shared evidence identities, explicit unsupported outcomes and offline Python/Swift parity vectors (#3679).

- Connect synthetic image and audio inputs through bounded preflight, actual redaction, local fixture providers, evidence fusion, clock lineage, unresolved-speaker review and conservative owned-buffer cleanup, with cancellation and resource-failure controls (#3204).

- Bind native Apple audio capture to explicit microphone permission and ambient consent, with interruption and cohort fences, bounded local PCM delivery, and owned-buffer cleanup accounting (#3680).

- Add local fixed ambient-draft evaluation with separate omissions, unsupported
  claims, contradictions, speaker/experiencer attribution and negation rates,
  conservative small-slice suppression, descriptive confidence intervals and
  revision-bound blinded review imports. Bundle hand-authored synthetic encounters;
  no clinical validation or autonomous action is implied (#3822).

- Dependency-free, counts-only PDF hidden-content inventory for annotations,
  form values, embedded files, XFA, layers, JavaScript, OpenAction, Launch and
  incremental revisions, including superseded definitions. Strict/review
  policies and explicit PDF asset preflight expose controlled findings without
  overriding existing raster-budget abstentions (#3824).

- Add six executable synthetic multimodal validation packs with artifact-bound blinded review, independent disagreement adjudication, non-compensable privacy/provenance failures, and suppressed case-level confidence intervals; no completed clinician review or clinical-validation claim (#3207).

- Dedicated Linux/macOS lightweight multimodal CI tests, synthetic eval and
  parser fuzz coverage, with required-resource checks and a zero-skip gate (#3811).

- Fixed, versioned OpenPHI-Vision document, slide-label, mixed-script and
  two-patient packet fixtures with verified pixel/gold digests, critical flags,
  packet splits and value-free loader representations (#3829).

- Add executed OpenPHI-Vision synthetic leakage controls and immutable EdgeHealthBench device profiles with separate privacy, quality, utility, abstention, parity and measured resource gates (#3205).

- Add aligned offline Python and OpenMedKit non-ECG waveform acquisition
  contracts for PPG, respiration, pressure and capnography, with controlled
  quality states, content-free reports and explicit reviewer confirmation.
  These engineering checks expose no derived vital signs or alarms (#3840).

- Align actual audio, finalized transcript, ECG and image evidence through explicitly bound monotonic clocks, qualified drift/uncertainty envelopes and discontinuity exclusions, withholding ambiguous translations for review (#2819).

- Mute timed identifiers in a separate local PCM buffer under the original retention deadline; uncertain alignment withholds the entire derivative (#3838).

- Gate local OpenMedKit multimodal work on Apple thermal notifications, measured queue age and rolling latency, with explicit cadence/window limits, sustained cooling before recovery and value-free evidence (#3836).

- Shared consent, capture interruption, language and policy abstention codes with
  strict stage gates and code-specific v2 wire versions. Legacy abstention and
  provider-result records retain byte-identical v1 serialization (#3834).

- Gate ambient capture on unanimous consent in Python and OpenMedKit, with explicit interruption/resume, non-renewable retention, revocable owned-memory references and draft-only review exports with conservative deletion accounting (#3208).

- Add an isolated local MLX Whisper streaming provider on Apple Silicon through the optional `edge-asr` extra, with bounded PCM, private partials, stability and PHI gates, word timing, language confidence, explicit unknown speakers and cancellation cleanup (#3203).

- Flag ASR hypotheses over non-speech audio and repetition loops for review, using bounded provider statistics, voice-activity evidence and content-free decisions (#3815).

- Score fixed transcript pairs with deterministic WER, CER, clinical-term error rates, identifier preservation and streaming revision churn, using counts-only reports and bounded uncertainty estimates (#3821).

- Route finalized transcripts by language confidence in Python and OpenMedKit, with installed-pack detectors, token-boundary code-switch splits, exact source offsets and explicit review before release (#3819).

- Optional bounded local audio sample conversion for ASR, with explicit channel
  policy, anti-alias filtering, PCM16 output, rational timing lineage, protected
  buffers and reviewer-confirmed handoff. Add the aligned on-device OpenMedKit
  converter and synthetic offline safety controls (#3673).

- Explicit offline document, transcription and ambient-draft CLI adapters over
  injected session services, with separate protected/evidence outputs, consent
  and review gates, interruption cleanup and synthetic examples (#3678).

- Add bounded local speech endpoints in Python and OpenMedKit with injected detectors, exact sample boundaries, explicit uncertainty and gaps, audio-free state and cancellation cleanup (#3674).

- Add a local SmolVLM2 adapter on Apple Silicon through the optional `edge-vlm` extra, with pinned asset provenance, bounded image admission, mandatory generated-text screening, and an opt-in synthetic real-device qualification profile (#3202).

- Add executable synthetic VLM preprocessing conformance in Python and OpenMedKit, with versioned pixel operators, exact coordinate and mask checks, bounded tensor tolerances and stale qualification/evidence rejection (#3684).

- Waveform manifest metadata and v1.1 profiles for EDF-, WFDB- and DICOM-ECG-shaped
  inputs, explicit non-pixel DICOM admission, bounded waveform ceilings and
  saturating decoded-memory plans. Legacy v1 serialization stays unchanged;
  unknown WFDB source types still abstain. Resource admission is non-diagnostic
  and does not qualify readers or clinical use (#3814).

- Add bounded, local-only Python and OpenMedKit WFDB ECG reading for formats
  16, 212 and 80 with windowed integer outputs, streamed checksum verification,
  value-safe metadata and MIT annotation summaries, synthetic privacy fixtures
  and explicit human review boundaries (#3827).

- Attach ECG timing candidates to complete lead-specific waveform windows, original fiducial brackets and transform/quality provenance, with source-verified metadata replay and protected local sample access (#2810).

- Compare OCR/VLM field observations with explicit text, geometry, semantic and confidence policies; preserve original values only for permitted agreements and route conflicts with source citations to bounded review (#2799).

- Run a pinned, user-supplied d1-omni-600M snapshot on CPU for local text, image, and English voice-command decisions. Record the model revision, license label, and license-file digest separately from the Apache-2.0 adapter (#4263).

- Add bounded local speaker-diarization observations and an optional CPU adapter with explicit acoustic uncertainty, pinned caller-supplied artifacts, cancellation and alias lineage; clinical roles remain separate (#3676).

- Reconcile fixed overlapping ASR outputs by exact token/timing evidence, preserving ambiguous alternatives and explicit gaps, emitting existing transcript revision events, and retaining PHI-withholding control over release (#3675).

- Generate bounded non-diagnostic waveform stimuli with declared event timing and synthetic device metadata (#2850).

- Offline synthetic dialogue rendering through licensed local speech adapters,
  sample-exact PHI chunks and word timing manifests, a model-free waveform fixture,
  and seeded noise, gain, overlap and bandpass augmentation provenance (#3831).

- Generate reproducible synthetic DICOM files with paired metadata, burned-in identifier masks, annotation and ruler geometry, native pixel roundtrips and source-bound privacy-mask lineage (#2849).

- Compare packet-scoped identity digests, page numbering, rendered pixels, template anchors and continuation cues across document pages; preserve original evidence and masks when splitting or quarantining inconsistent groups (#2805).

- Gate fresh image exports on actual full-frame and carrier inspection, resolved critical-region masks, verified transform lineage and residual detection, with value-free regional evidence and no partial output on failure (#2795).

- Gate sustained local VLM execution and speech PHI screening on measured latency, queue age, fresh thermal state and memory pressure, preserving fallback history and withholding stale outputs (#2820).

- Add bounded local EDF/EDF+ readers for Python and OpenMedKit with windowed
  integer/scaled samples, withheld identification/date/annotation text, explicit
  discontinuous gaps, controlled diagnostics and reviewer-confirmed handoff (#3826).

- Add bounded, entity-safe HL7 aECG readers in Python and OpenMedKit with
  separate rhythm and representative-beat signals, withheld identifying
  metadata, controlled rejection codes and mandatory review notices (#3839).

- Extract review-only ECG rate, PR, QRS and QT candidates from freshly quality-gated samples, retaining original lead fiducials and algorithm provenance while withholding ambiguous or disagreeing measurements (#2809).

- Local, metadata-only ambient correction ledgers in Python and OpenMedKit,
  with revision-bound authority, dependent claim invalidation, deterministic
  replay, and explicit review guards on current exports (#3682).

- Assemble ambient note drafts from finalized, PHI-screened, role-reviewed transcript evidence with original-offset citations, local claim verification, conflict holds and current clinician-custody checks before local export (#2816).

- Own bounded transient audio buffers, enforce non-renewable session deadlines, and verify lifecycle cleanup of declared buffers and enrolled local files with value-free receipts and conservative crash recovery (#2818).

- Associate form values and controls with original visual labels and sections, retain ambiguous alternatives, and require exact-content association and handwriting review before protected structured export (#2797).

- Opt-in experimental single-asset REST preflight with in-memory binary intake,
  core report byte parity, bounded manifests and bodies, and content-free errors
  and access logs (#3835).

- Add the opt-in, authenticated `POST /v1/systemone` route and Python client method. The route de-identifies text and question criteria before local decision scoring and records a text-free audit (#4264).

- Run the pinned d3-edge model on CPU for local text, image and video decisions with an explicit custom-code allowlist (#4262).

- Multimodal and ambient STRIDE threat model mapping media, artifacts, capture,
  retention, provenance and review/export threats to enforcing code/tests or
  tracked gaps, with offline dangling-reference and publication regression gates (#3830).

- Contain optional media decoder probes in disposable Linux workers with hard resource limits, denied writes/network/process creation, content-free outcomes and synthetic crash/recovery controls (#3206).

- Render deterministic synthetic clinical forms, letters, labels and fax-like pages with actual glyph boxes, PHI truth, page reading order and reproducible scan corruption, preserving hidden annotations and source-linked image evidence (#2848).

- Bounded, offline DICOM ECG multiplex decoding with physical calibration,
  source-coded channels, relative skew, withheld annotation counts, static
  rejection codes and explicit reviewer confirmation (#3825).

- Record actual DICOM decoding and display transforms in reproducible digest chains, bind downstream image regions and local VLM evidence to their pixels, and reject stale or unreproducible evidence (#2801).

- Redact ECG fields and rendered annotations together, with source-bound review, cross-surface identifier matching, verified in-memory PNG export, unchanged waveforms and refusal on residual identifiers or unknown coverage (#2811).

- Keep ambient speaker-role hypotheses separate from aliases and require exact-source reviewer decisions before role-sensitive extraction and note finalization, with explicit provisional drafts and stale-attribution rejection (#2817).

- Bounded HEIF/M4A header preflight in Python and OpenMedKit, with primary image
  geometry, item-role and EXIF/XMP presence inventory, declared audio metadata,
  decoder-required results, value-free refusals and shared synthetic fixtures
  (#3841). No media decoding or metadata-value extraction is performed.

- Opt-in BigTIFF pyramid metadata preflight in Python and OpenMedKit, with
  declared tiled IFD-chain/SubIFD profiles, bounded directory and tile-table
  traversal, value-free failures and shared synthetic geometry fixtures (#3683).

- Verify complete whole-slide tile references, original source coordinates, transform history and tissue-selection evidence before computing protected feature aggregates with value-free provenance (#2802).

- Keep handwritten alternatives explicitly unverified and gate structured exports on exact-candidate reviewer selection or correction, retaining original visual coordinates and content-free review lineage (#2798).

- Screen localized OCR and visual text for instruction cues, quarantine complete implicated regions, and require exact-content policy or reviewer release before including held text in prompt data (#2804).

- Gate ECG measurements on versioned per-lead missingness, clipping, flatline, drift/noise proxies and acquisition calibration, with fresh source/sample binding and explicit review before downstream callbacks (#2808).

- Propagate protected source regions through bounded affine, crop and raster stages, retaining coordinate identities and failing closed on coverage holes, singular transforms or lost mask support (#2803).

- Withhold bounded provisional speech until context is finalized and local PHI screening resolves identifiers, preserving known redactions across context changes and discarding pending text on overflow or deadline expiry (#2815).

- Carry verified local images and bounded video clips through Python and MCP decision requests and the System One bridge over loopback or a Unix socket. Strip metadata before dispatch and keep media out of audit logs (#4261).

- Add an experimental CPU ONNX streaming speech adapter for pinned local character-CTC exports, with bounded timed hypotheses and content-free reports (#3842).

- Export a strict, self-contained Draft 2020-12 schema for provider capability matrix records, sharing Python identifiers, bounds and outcome/reason combinations (#3118).

- Add offline `openmed multimodal preflight` with opaque reports, bounded headers, shared resource admission and opt-in symlink-safe directory traversal (#3053).

- Compare versioned local multimodal provider capability declarations against
  content-free modality profiles, with stable exact, transform-required,
  unsupported and missing-capability JSON and Markdown reports (#3095).

- Add deterministic DICOM series sampling with acquisition-aware geometry coverage, bounded native previews, source-bound manifests, and local VLM drafts that distinguish selected evidence from unexamined frames (#2793).

- Ship bounded synthetic malformed-header fixtures exercising the existing multimodal preflight and batch contracts (#3007).

- Run ordered multimodal batch preflight with shared per-asset reports, aggregate ceilings, duplicates and explicit stop policies (#3009).

- Add a bounded Python session for injected local image, PDF and streaming-audio providers, with preflighted immutable snapshots, explicit ownership, cooperative cancellation and metadata-only ordered results (#3677).

- Added deterministic synthetic malformed PDF and DICOM header fixtures with
  recorded pre-decode boundaries, expected reason codes and payload digests,
  plus offline regression tests (#3094).

- Added a bounded, dependency-free DICOM transfer-syntax preflight that classifies
  declared file-meta transfer syntaxes into closed native, optional-decoder,
  review, and unsupported outcomes with stable reason codes, and reports no
  patient tags, non-transfer-syntax UIDs, pixels, or paths, plus offline tests
  (#3089).

- Plan bounded multiresolution whole-slide tiles with explicit source transforms, overlap, conservative tissue-mask filtering, auditable exclusions and declared concurrent buffer ceilings (#2794).

- Measure bounded image resolution, exposure, contrast, sharpness and optional blank-margin quality before local visual extraction, with explicit reacquisition or review reasons and inference suppression on failure (#2800).

- Offline critical transcript-token classification and value-free confirmation
  holds in Python and OpenMedKit, with fixed citation propagation, current-evidence
  reviewer receipts, guarded export permits and unchanged local dosing checks (#3820).

- Track transcript insert, delete, replace, timestamp-shift and finalize operations with stable segment/token identities, deterministic span remapping and explicit invalidation of ambiguous citations (#2814).

- Review ECG lead identity, expected sets, display positions and grouped acquisition timing before canonical reordering, with explicit rhythm-strip declarations and value-free non-diagnostic findings (#2807).

- Maintain session-scoped speaker aliases through explicit diarization relabels, merges and splits, with atomic revisions, value-free lineage and reviewer-confirmed clinical roles (#2813).

- Preserve distinct image, OCR, metadata and normalized-fact sources in bounded fused-evidence graphs, with source coordinates, typed derivations, deterministic reports and propagated review holds (#2796).

- Add deterministic edge-VLM execution memory plans with explicit device budgets, bounded preprocessing estimates and local-only abstention before allocation (#2792).

- Define an offline edge-VLM provider contract with bounded image/prompt inputs, source-linked evidence, model/preprocessing digests, shared abstentions, content-free reports and explicit human review for non-diagnostic drafts (#2791).

- Define an offline streaming-ASR provider contract with typed audio, hypotheses, token timing, provenance, bounded session accounting and explicit cancellation (#2812).

- Define a non-diagnostic ECG waveform input contract with canonical lead ordering, explicit unit and ADC calibration, aligned timing, missingness masks and digest-only provenance (#2806).

- Bind versioned non-diagnostic notices to multimodal review references and
  Python/OpenMedKit vision generations, with strict decoding, notice-preserving
  JSON/CLI output, explicit reviewer confirmation guards, shared synthetic wire
  fixtures and public result registry checks. Structured vision results carry
  the fixed catalog notice (#3828).

- Add deterministic Draft 2020-12 JSON Schema exports for the multimodal
  preflight artifacts (asset manifests, asset batches, abstention records,
  processing summaries and provider result envelopes) with offline resolution,
  pinned rendering digests and drift tests binding each document to its Python
  loader (#3051).

### Security

- Require the typed `externalData` option for browser ONNX Runtime and WebGPU session loading. Reject remote or query-bearing shard locations, duplicate shard paths, and untyped `sessionOptions.externalData`. Check declared per-shard and configured total byte limits before creating a session, and include the shard declarations in the session cache key (#3934, #4249).

- Enforce conservative, policy-selectable asset limits before Python image,
  PDF and DICOM pixel redaction decodes media, with bounded header reads,
  runtime page/frame guards and code-and-number-only admission errors (#3832).

- Admit DOCX, XLSX, PPTX, EPUB and ODT ZIP containers against the existing
  archive-safety limits before parsing, verify actual member sizes with bounded
  decompression, and report archive failures using content-free codes/counts
  (#3812).

- Bounded local TIFF/BigTIFF slide de-identification in Python and OpenMedKit:
  remove associated images and identifying metadata while preserving pyramid
  payloads and reporting roles, counts and digests. Refuse DICOM whole-slide
  label/overview outputs unless explicitly retained after verified pixel
  redaction and reviewer confirmation. Synthetic fixtures cover privacy and
  hostile layout controls; structural removal does not certify pixel privacy (#3817).

- Screen buffered Python MLX and OpenMedKit Compass generations with injected
  local PHI detectors and same-asset identifier digests. Bind release decisions
  to metadata, abstain on detector failure or timeout, and suppress reconstructable
  token IDs. Callers must supply a local guard and asset provenance to release text (#3813).

- Local barcode, QR and DataMatrix region detection across image, DICOM pixel
  and PDF raster redaction, with a caller-installed optional ZXing backend,
  deterministic fake, payload-free coverage reports, explicit unavailable
  coverage policy and residual-code verification (#3816).

- Require OAuthLib 4.0.1 or newer in the optional cloud and Prefect integrations to fix device-code token validation. [CVE-2026-49272](https://github.com/oauthlib/oauthlib/security/advisories/GHSA-3jp2-3mrg-2vxc)

- Fail closed before publishing redacted DOCX, XLSX, and PPTX packages with uncovered OOXML content. Clear properties, custom XML, alt text, thumbnails, printer settings, and presentation template text. Refuse unsupported hidden carriers with category, count, and digest evidence before touching the destination. Caller-supplied output streams must be seekable and writable, and successful exports replace and truncate existing stream contents (#3810).

### Changed

- Decision result schemas accept a model-weight license label and an optional license-file digest bound to an immutable revision. GLiNER2 uses an explicit declaration or the loaded snapshot's local model card. Custom GLiNER2 and GLiClass revisions without a license declaration or applicable local evidence report `NOASSERTION` (#4263).

- Use the stable 1.x release of the optional `yasbd-lib` sentence segmentation backend (#3596).

- Group multimodal guides into a dedicated workflow-ordered section with an
  overview of supported contracts and experimental surfaces, preserving all
  existing page URLs (#3845).

## [3.2.0] - 2026-10-30

Global languages, synthetic clinical data and local decision-model backends.
This release candidate was prepared on 2026-10-30 from v3.1.0 and retains the
model catalog, artifact pins and registry pointer targets. Publication and the final release
date remain pending. See the [release notes](docs/release/v3.2.0.md) and
[migration guide](docs/migration/3.1-to-3.2.md).

### Breaking Changes

- Burned-in synthetic rendering now requires covering fonts and complex-script shaping; missing default fonts require explicit `font_fallback=True` (#3868).
  Dataset-recipe callers can opt into checked image fallback through
  `builtin_recipe_generators(font_fallback=True)`; the policy is provenance-bound.

- Require Python 3.11 or newer for the v3.2 development line so dependency
  security fixes can be installed. Upgrade Python 3.10 environments before
  updating OpenMed; published v3.1.0 remains available for the older interpreter.
  See the [dependency migration guidance](docs/security/dependency-policy.md#python-311-floor-and-the-snowflake-filelock-override).

### Added

- Record resolved source identity, available source license, toolchain versions
  and exact file inventories for MLX, ONNX and CoreML exports, with an explicit
  offline provenance verifier.

- Document existing synthetic generators, offline examples, public exports and
  dataset provenance limits in a shared navigation group (#3896).

- Document local decision-model support, native backend limits, compatible server requirements, and the pinned MedDecider NLI qualification recipe.

- Add offline decision-backend qualification with development-only threshold fitting, held-out evaluation, value-free reports and explicit calibration profile output.

- Generate structured multilingual synthetic dialogue with grapheme-safe spans, Journey fact evidence and explicit adjudication truth (#2846).

- Validate synthetic releases against disclosure, lineage, licenses, withdrawals, benchmark contamination and subgroup utility evidence (#3214).

- Add language-family adapter distillation plans, per-language teacher loss helpers, and non-compensable edge promotion gates.

- Add deterministic dialect-distance policies for explicit fallback, ensemble routing, and abstention with value-free result metadata.

- Define the initial experimental low-resource language cohort and non-compensable recall, review, packaging and regression graduation gates.
  The live inventory includes explicit augmentation-only generators independently of model-backed language support.

- Lock the language readiness Markdown contract to synthetic golden snapshots and escape version code spans safely (#3122).

- Build minimal native-language reviewer packets with opaque item IDs, separate provenance manifests and closed-code decision imports (#2864).

- Merge native-review labels through explicit policy-bound adjudication, invalidating stale projections and ambiguous supersession chains (#3696).

- Add configurable morphology-aware clinical label projection with exact code-point, grapheme and byte offsets, and explicit ambiguity review.

- Add an offline translation guard for protected terminology, numeric values, placeholders and span maps, with explicit surface-check limits.

- Add explicitly marked augmentation-only synthetic notes for six national-ID-only or user-model language routes, with validator-backed identifiers and value-free failure diagnostics.

- Add deterministic rare-case synthetic privacy stress records with configurable attribute tiers, value-free risk labels, and linkage-attack truth.

- Add deterministic synthetic patient-intake conversations with causal turn-level PHI, assertion, revision, consent, and provenance labels.

- Expose typed GLiNER2.5 entities, classification, relations and JSON extraction, six checkpoint capability records and a local fixed-option decision backend with opt-in offline checkpoint checks.

- Add a pinned local GLiNER2.5 language-decision benchmark with synthetic fixture digests and value-free comparisons against deterministic routing.

- Detect and convert suspected Zawgyi Burmese before routing, preserving source offsets and abstaining on mixed encoding evidence (#3889).

- Extend fixed-option decisions with named question sets, per-question definitions, ordered levels and System One converters; preserve the 1.0 contract, reject unsupported question context, and keep malformed Unicode out of exception payloads.

- Add an opt-in System One and Decisions server backend with loopback defaults, explicit non-PHI private-network approval, bounded responses and deadlines, and typed transport failures.

- Extend synthetic golden date and identifier traps across fourteen low-resource locales, with exact spans, hard negatives, deterministic masks, and explicit coverage inventories.

- Add declarative localized medical-record-number labels shared by semantic merging and safety sweeps, retaining exact identifier spans and label-free negative controls.

- Detect UK postcodes through the English en_GB overlay, including bounded address context for lookalike inward codes and explicit UK detection aliases.

- Add an experimental Sinhala route for user-supplied models, structural Sri Lanka NIC handling and synthetic script-aware surrogate approximations without adding bundled model support.

- Recognize short Thai address lines without consuming adjacent native-script date spans.

- Propagate context-gated national-ID validator rejections through semantic merging and safety sweeps while preserving unrelated and validated spans.

- Keep six-digit Bengali PIN codes detectable near dotted date fragments by requiring a four-digit date year.

- Add a GLiClass v4 fixed-option decision backend over optional torch and ONNX runtimes, retaining calibrated and initial scores without request text and rejecting malformed backend settings with value-free errors.

- Record surrogate-provider versions and digest-only probe receipts, and expose
  optional strict drift checks for the seeded synthetic corpus (#3893).

- Package and install signed offline language bundles with explicit resource, license, checksum and synthetic self-test gates (#2866).

- Activate verified local language bundles with qualified task records, atomic registry generations and explicit rollback (#3695).

- Generate seeded Devanagari and Telugu name surrogates from disjoint,
  well-formed aksara while preserving token shape (#3892).

- Generate local-convention African address and town surrogates, with mask
  fallback when source-disjoint vocabulary is exhausted (#3891).

- Add an opt-in live surrogate quality gate with deterministic per-language and per-label checks, hash-only reports, and explicit documented approximation exemptions.

- Generate opt-in native-digit and native-calendar synthetic dates while respecting historical month bounds (#3886).

- Render generated identifiers, phones and shifted dates in the source digit system and grouping (#3871).

- Detect native-calendar month-name dates with exact spans and value-free calendar tags (#3866).

- Shift Solar Hijri, Ethiopian and Thai Buddhist-era dates within bounded native-calendar ranges (#3867).

- Shift declared Hijri and Bikram Sambat dates through bounded, digest-verified permissive calendar tables (#3888).

- Add synthetic fhir records with bounded offline contracts, synthetic controls
  and documented behavior (#2840).

- Add synthetic omop cohorts with bounded offline contracts, synthetic controls
  and documented behavior (#2841).

- Add synthetic lab time series with bounded offline contracts, synthetic controls
  and documented behavior (#2843).

- Add synthetic medication courses with bounded offline contracts, synthetic controls
  and documented behavior (#2844).

- Add synthetic prior-authorization packets with bounded offline contracts, synthetic controls
  and documented behavior (#2842).

- Add synthetic clinical note grammars with bounded offline contracts, synthetic controls
  and documented behavior (#2838).

- Add synthetic longitudinal trajectories with bounded offline contracts, synthetic controls
  and documented behavior (#2839).

- Compose existing synthetic generators through a versioned transactional local dataset CLI (#3693).

- Add deterministic synthetic dataset partitions that preserve shared trajectory,
  derivation lineage and transitive ancestry, with explicit unmet-stratum export
  refusal (#3692).

- Report independent synthetic fidelity axes, Wilson intervals and aggregate
  reference distribution comparisons without retaining reference records (#2852).

- Bind synthetic image/text/label pairs to permissive declarations and reproducible transform chains (#2851).

- Validate synthetic artifact facts, times, labels and coordinates against shared Journey truth (#3694).

- Gate multilingual corpus shard uses on declared license, consent, translation lineage and restricted user-supplied custody (#2869).

- Package controlled synthetic recipes and evidence into canonical offline-verifiable release capsules (#2854).

- Add clinical transliteration provenance with bounded offline contracts, synthetic controls
  and documented behavior (#2857).

- Add local abbreviation mining with bounded offline contracts, synthetic controls
  and documented behavior (#2858).

- Add code-switch span projection with bounded offline contracts, synthetic controls
  and documented behavior (#2860).

- Add deterministic metadata-only native-review selection with scarcity, disagreement,
  diversity ties, and simultaneous language, label and total budget caps (#2863).

- Add independent-source cross-lingual pseudo-label consensus with explicit
  adjudication for conflicting or overlapping projections (#2862).

- Added a bounded, value-free synthetic memorization audit that fingerprints
  protected reference material, blocks exact, paraphrase-style and exposure
  matches on configurable signals, and renders canonical digest-only JSON
  evidence with offline golden tests (#2853).

- Added a strict, fail-closed synthetic dataset license and lineage manifest
  validator that binds source class, SPDX license expression, generator digest,
  model provenance, bounded dependencies and the redistribution decision, and
  renders canonical reason-code-only reports (#3099).

- Add language coverage diffs with bounded offline contracts, synthetic controls
  and documented behavior (#3101).

- Add clinical language readiness with bounded offline contracts, synthetic controls
  and documented behavior (#2855).

- Audit synthetic script tokenization fragmentation, unknown-token rates,
  grapheme splits and offset recovery against pinned local limits (#2856).

- Stratify language uncertainty and minimum-detectable-effect planning without ranking underpowered slices (#2865).

- Gate paired multilingual checkpoint changes against every declared last-green language/label cell (#2870).

- Added versioned, offline JSON Schemas for the synthetic training records the
  package already emits (`locale_phi_example`, `burned_in_annotation`,
  `social_history_example`, `section_label_record`,
  `translation_augmented_example`), with `record_schema_id`, schema and
  fingerprint export helpers, deterministic file writing and a `validate_record`
  check that pairs schema validation with offset invariants and rejects records
  claiming real PHI (#3895).

- Generate seeded synthetic HL7 v2 ADT, ORU and ORM messages with a field-level
  PHI truth manifest addressed by segment, field, repetition, component,
  subcomponent and raw-text offsets across encoding-character variants, escape
  sequences, repetitions, timestamp precisions, free text and Z-segments. A
  value-free leakage harness reports residual PHI after `redact_hl7v2()` by
  field position and label (#3884).

- Generate seeded synthetic C-CDA documents (CCD, discharge summary, progress
  note) with element-level PHI truth, narrative-to-structured links and
  placeholder codes, plus a value-free leakage harness over `redact_cda()`
  that reports residuals by element path and label and rejects remote schema
  or entity-bearing options (#3885).

- Added deterministic clinical language-pack readiness matrices with closed
  capability and state vocabularies, `sha256:` evidence digests, alias-normalized
  locale folding, byte-stable JSON/Markdown rendering and registry-derived
  entries, plus offline golden tests (#3100).

- Added the offline `openmed i18n check` locale-pack conformance command
  with one independent result per component, a closed set of stable reason
  codes, deterministic text/JSON output and offline golden tests (#3103).

- Add deterministic Nepali (`ne`) patterns for `+977` mobile and landline
  numbers, context-gated citizenship-certificate and national identity card
  numbers without checksum claims, numeric Bikram Sambat dates and postal
  codes, in Devanagari and ASCII digits. Add the `ne` number-separator entry
  and a synthetic `ne.jsonl` golden fixture. Nepali remains a user-supplied
  model route, and Hindi and Marathi outputs are unchanged (#3864).

- Detect Hausa, Yoruba, Igbo and Kinyarwanda month-name dates in day-month-year
  and month-day-year order from CLDR month vocabularies and common spellings.
  Yoruba and Igbo match NFC, NFD and unmarked forms on grapheme-safe spans; a
  month word without a day and year stays unflagged. Adds synthetic month-name
  fixtures, including a new Kinyarwanda golden fixture (#3865).

- Support native GLiFormer and current GLiNER2 / GLiNER2.5 NER through
  `analyze_text`, `ModelLoader.create_pipeline`, and `openmed.ner.infer`, with
  optional `gliformer` / `gliner2` extras, index-free checkpoint selection,
  device-isolated caches, offline loading, exact spans, and disease-label
  defaults for `OpenMed/GLiFormer-BioNER-Disease-Base-v1` (#4329).

### Changed

- Write independent CoreML package manifests using schema v2 while retaining
  schema v1 conversion observations and sibling labels outside packages. Keep
  v1/v2 segmenter validation compatible; move variable export observations out
  of canonical artifact metadata. See [export provenance](docs/export-matrix.md#producer-provenance-and-offline-verification).

### Fixed

- Shift Chinese, Japanese and Korean marker-based dates without dateutil, retaining numeric field widths, whitespace, two-digit years and source digit systems (#4328).

- Keep HTML entity highlights aligned with original source offsets across escaped characters, preserving source text and metadata escaping (#4326).
  Crossing, nested and adjacent spans retain each label's exact source coverage.

- Make security-support guidance version independent and distinguish published stable releases from candidates (#4131, #4133).

- Require banking context for pattern-only SWIFT/BIC matches so clinical section headers remain intact; retain contextual codes and model detections (#4152, #4230).

- Preserve every splitlines separator, including form-feed PDF page breaks, in plaintext geometry and redaction boundaries (#3567, #4228).

- Keep active-learning queues retryable when event persistence fails, applying queued and labeled memory updates only after a successful append (#4203, #4220).

- Preserve teacher identities on typed weak-label spans, keeping typed and mapping consensus consistent without mutating caller-owned spans (#4202, #4219).

- Register `OpenMed/GLiNER2.5-BioNER-Disease-Base-v1` with its disease label
  default and recognize saved GLiNER2.5 boundary-extractor configurations for
  offline local loading.

- Retain the `openmed.service.schemas.DECISION_SCHEMA_VERSION` compatibility
  export while adding the decision 1.1 question-set contract.

- Refresh the wheel-size baseline from verified current-master artifacts after accepted library growth, retaining 10% headroom and independent CI measurement.

- Refresh the exact service-image timezone-data pin to the available Debian Forky release so image builds, SBOM generation and vulnerability scans can complete.

- Preserve registered non-CJK honorifics and grammatical cues in person
  surrogates, and retain Vietnamese family-first order (#3887).

- Keep Arabic (`ar`) and Amharic (`am`) name, city, and street surrogates in
  the source script. Arabic-script spans use Faker's `ar_AA` names and curated
  synthetic Egyptian place templates unless a regional locale ships
  Arabic-script data; Ethiopic spans recombine the curated `am` values, and
  `LocalePhiGenerator` emits native-script names and addresses for both
  (#3863).

- Load GLiNER2 checkpoints with the `gliner2[local]` package's architecture-aware
  extractor and retain native span offsets and confidence scores instead of
  attempting to use older `gliner` classes (#4329).

## [3.1.0] - 2026-10-20

Governed clinical workflows, reviewed clinical evidence, interoperability and
privacy hardening. The baseline is v3.0.0. This SDK candidate retains existing
model artifacts and pointer targets; synthetic validation does not establish
clinical efficacy. Package publication remains a separate release action.

### Breaking Changes

- Keep v3.1.0 with the maintainer-approved security exception for
  `ApprovalReceipt` and `AggregateDPRelease`. Preserve the existing privacy
  fixes; require migration for their constructor and public-record changes.
  The readiness gate admits exactly ten reviewed field removals against v3.0.0,
  retains them in signed evidence, and rejects unrelated breaks or reuse of
  this exception in another minor or patch release. See
  [3.0-to-3.1](docs/migration/3.0-to-3.1.md).

- `AggregateDPRelease` now emits release schema version 2 and removes the
  `noise` and `seed_digest` fields from its public dataclass and serialized
  records. Update constructors and consumers to use the noisy `value`, budget
  accounting, and new `test_only` flag instead; ledger schemas and digests are
  unchanged. Previously written records containing both `value` and `noise`
  disclose their input aggregates and must not be treated as private releases.
  Seeded releases are synthetic-test-only and provide no production privacy
  guarantee; the CLI now requires `--test-mode` with `--seed`. Omit the seed for
  production system randomness (#3723).
- Gaussian helpers now use analytic privacy-profile calibration, including
  epsilon above one, and record `calibration_method` in spend records. Noise
  scales, utility estimates, and seeded Gaussian outputs intentionally change;
  unrepresentable calibration fails closed. Update deterministic expectations
  without restoring the invalid classical scale (#3724).

- Bound the FHIR Bulk Data and SMART ingestion job managers. Starts beyond
  `OPENMED_SERVICE_BULK_MAX_RUNNING_JOBS` return `503` `bulk_jobs_saturated`
  with `Retry-After` before any task or output directory exists. Terminal
  records expire after `OPENMED_SERVICE_BULK_JOB_TTL_SECONDS` and are capped by
  `OPENMED_SERVICE_BULK_MAX_RETAINED_JOBS`, oldest first; running jobs are never
  evicted. Request tuning now has server ceilings, including a one-second
  minimum poll interval; out-of-range values return `422` (#3909).

### Added

- Add five runnable, offline synthetic clinical workflow evidence examples,
  with deterministic digest/ID/code-only reports and fail-closed controls (#3794).

- Export deterministic, self-contained private-training JSON Schemas with stable
  IDs, bounded metadata, privacy-safe metric conditions and offline validation
  guidance (#3054).

- Detect GIF, WebP and BMP media types in bounded multimodal preflight (#3833).
- Add an offline synthetic NLI/guarded-relation example with explicit
  development and calibration-double backends, evidence bindings and
  human-review priorities; smoke checks guard projections and API drift (#3761).

- Opt-in local NLI verification for summarization and grounding, with retained
  contradiction and abstention outcomes, offset- and digest-bound audit records,
  typed backend refusals and unchanged default serialization. Source and claim
  text are omitted from verification metadata; no trained model is required
  for explicit synthetic heuristic checks (#3987).

- Report exact package/version exposure for the core install and each optional
  extra in the vulnerability gate, with offline uv exports, value-free scanner
  diagnostics and a static import guard for reviewed extra-only packages.
  Exposure informs review without changing severity thresholds or CVE waivers (#3758).

- Added a bounded, offline pure-Python Circe cohort-expression mapper with
  digest-bound exchange custody, explicit semantic loss reports, synthetic
  membership round trips, and no SQL or bundled vocabulary (#3804).

- Added fail-closed Python evaluation sessions composing sealed manifest and
  holdout verification, injected execution/scoring, overlap forensics, blinded
  review and budgeted feedback, with content-free durable checkpoints and
  at-most-once feedback claims (#3777).

- Added action-class approval quorum policies over live consumed authorizations,
  distinct-role and requester exclusions, value-free decisions, and durable local partial
  approvals with expiry, replay protection and action-change resets (#3781).



- Added bounded identifier-only agent scheduling with explicit read concurrency,
  exclusive effects, resource admission, cooperative cancellation and conservative
  restart checkpoints through an injected guarded dispatcher (#3672).


- Bound five governance JSON readers before decoding and return their existing
  typed malformed-input errors for excessive nesting, oversized input and
  invalid JSON. Cover every public governance JSON reader with bounded property
  tests and verify consent rejection through the MCP error envelope (#3779).

- Added offline chart-abstraction scoring with synthetic gold fields, separate
  abstention errors, fact-bound source-support counts, field-type slices and
  deterministic value-free Wilson intervals (#3788).

- Added local Journey-to-chart-abstraction evidence production with explicit
  source-origin declarations, digest-bound review receipts, and persistent,
  value-free coverage blockers for missing, unsupported or conflicting evidence
  (#3778).


- Add an offline synthetic SDOH/temporal/timeline example with explicit reference
  time, authored event axes and controlled labels/offsets/states-only output;
  smoke tests reject API drift, external arguments and source/date output (#3760).
- Registered SDOH extraction scoring with independently authored synthetic gold,
  a reproducible counts-only baseline, retained known misses and an eval-only
  native SHAC status view that reports unavailable data without zero scores.
- Add explicit language-aware SDOH extraction with per-category unsupported,
  processed, skipped and failed outcomes. Declare English support for packaged
  cue tables and built-in extractors, retain legacy English dispatch, and keep
  audit output limited to category metadata, counts and offsets (#3797).
- Stage NLP-derived OMOP loader rows as ordered approval-bound batches with
  exact span lineage, vocabulary snapshot checks and rollback evidence.
  Replacement proposals preserve prior pipeline digests and explicitly review
  tombstones before inserts; row values remain in protected local memory.
- Add an explicit local SQLite OMOP batch committer with row-state-bound
  previews, mandatory injected approval/admission/custody checks, atomic
  idempotency receipts and read-only recovery of unknown commit outcomes.

- Export aligned SDOH evidence as passive R4 Observations and offset-linked
  Provenance, with caller-supplied per-record terminology, pinned HL7 categories,
  preliminary review states, explicit losses and preserved sensitive-use labels.

- Add offline `clinical sdoh`, `clinical relations` and `clinical timeline`
  commands over validated analyzed spans. Emit value-free review records,
  require explicit temporal references and links, and reserve new private
  output files without loading NER models or downloading artifacts.

- Import-free effect-path inventory and local/CI guards for unclassified
  HTTP/database effect candidates and built-in MCP, REST, CLI and Journey
  dependencies reaching legacy FHIR/OpenMRS write-back paths. Keep narrative
  extraction independent of legacy writer modules while preserving their public
  parser imports (#3780).
- Project export-ready clinical registry cases to protected local NAACCR XML
  files using a caller-supplied dictionary, field map and Journey fact resolver.
  Verify exact export and fact custody, validate declared types and lengths,
  report omitted fields, and use opaque patient keys without submitting records
  or bundling registry dictionaries or edits (#3809).

- Project reviewed, evidence-bound clinical relations into offline FHIR R4
  reason links and relative-owned FamilyMemberHistory conditions, with
  source-free Provenance, reference checks and explicit projection losses.

- Typed Python and TypeScript workflow clients with strict metadata validation,
  bounded inspection retries and polling, one-attempt mutations and shared
  offline contract vectors (#3670).

- Default-disabled, authenticated REST workflow inspection, receipt submission
  and cancellation intent over an injected custody service, with bounded
  governance schemas and content-free responses (#3668).

- Offline `summarize` and `nli verify` CLI commands with bounded local inputs,
  value-free console results, explicit baseline selection, and exclusive private
  summary/metadata destinations (#3801).

- Metadata-only MCP governed workflow preflight, preview, status and human-review
  request tools. Server-held single-use consent protects handoff creation; no
  approval token or reviewer claim crosses MCP and no tool executes an effect
  (#3762).

- OpenMedKit metadata-only agent review, native OMOP preview, approval receipt
  and run-evidence parsers with shared Python conformance vectors. Local custody
  hooks record typed receipt observations and reject replay/changed actions;
  parsed evidence never grants clinical execution authority (#3669).

- Include governance, FHIR/OMOP write-back, lineage and MCP namespaces in the
  per-PR public API compatibility gate, with the same deprecation window and
  dependency-light capture of declared exports.

- Verify patient-keyed calendar-day shifts and emitted subject surrogates across
  five Journey source surfaces using bounded local witness processors. Keep
  protected values in memory and emit keyed proofs and counts; report missing
  format coverage explicitly. Release schema v1.1 adds consistency blockers
  while preserving v1.0 report parsing and historical signature verification.
  Bind the candidate's synthetic fixture to shared patient/date witnesses and
  regenerate its golden output; preserve the historical v3.0 inputs at their
  immutable tag (#3806).

- Add typed Python service-client grounding, profiling and cohort resolution,
  with explicit OpenAPI path coverage and documented operational exclusions (#3754).

- Project governed FHIR create/update attempts and refusals into deterministic,
  value-free R4 AuditEvents with injected clocks, opaque references, controlled
  reviewer categories and receipt digests. Preserve unknown commit state for
  recovery (#3787).

- Added an offline exact-source v3.1 agent candidate manifest runner,
  `openmed gates agent-release` and a release script with deterministic
  HMAC-signed, content-free gate decisions and fail-closed source checks (#3776).

- Added content-free v3.1 release-gate adapters for executed adversarial and
  recovery reports and versioned replay, reference-server and clinician-agreement
  inputs, with canonical source digests and fail-closed coverage checks (#3775).

- Added an offline DQD 2.9.0 results normalizer and subprocess-compatible command
  for the OMOP quality bridge, with value-free diagnostics, strict version and
  table allowlists, and synthetic leakage and status regression fixtures (#3799).

- Record purpose-ticket allow and deny decisions as value-free access events,
  with injectable sinks, a local append-only digest chain, and aggregate counts
  that exclude record selectors and values (#3793).

- Added an opt-in, exporter-free agent OpenTelemetry bridge with validated
  value-free phase spans, aggregate event counters and latency, omitted or
  hashed run IDs, and synthetic in-memory privacy/determinism tests (#3792).

- Added a locally signed native-measure evidence adapter with aggregate counts,
  pinned definition, value-set and engine custody, time-boundary conversion,
  and explicit drift-comparator parity and differences (#3789).

- Add offline qualification of caller-supplied local planners against synthetic
  grant, schema, minimum-data, review-stop and hostile-result scenarios, with
  counts-only reports and non-compensable critical gates (#3790).

- Added local revisioned agent-handoff storage with bounded review leases,
  atomic competing-decision refusals, exact action/evidence commitments and
  append-only opaque decision receipts preserved across restart (#3666).

- Added fail-closed purpose-ticket authorization for complete typed tool-result
  batches, with independent patient/encounter/namespace/snapshot scope checks,
  strict nested field projections, original evidence identity and content-free
  quarantine diagnostics. Privacy scanning remains a separate boundary (#3671).

- Added local, sealed blinded-review result import for summary evaluation, with
  exact artifact/rubric binding, citation and reviewer-agreement metrics, explicit
  incomplete/disputed states and synthetic-only release refusal (#3655).

- Added explicit, confirmation-bound terminal recovery journal retirement, sealed
  digest/count records, non-resumable retired dispositions, and restart-safe
  checkpoint cleanup with summary anchor verification (#3791).

- Added Doccano relation-extraction JSONL import and export for the versioned
  annotation envelope, with de-identification digest binding, declared loss for
  unsupported fields, review states and embeddings, controlled label and
  relation normalization, and `--format doccano` CLI support (#3807).

- Add governed workflow CLI plan/preview, inspection, human-review request,
  cancellation and explicit resume over caller-injected local services. Bind
  resume to exact action/state/receipt custody, keep inputs protected and outputs
  value-free, and distinguish denial, review, cancellation, conflict and missing
  adapters with stable exit codes (#3667).

- Add versioned synthetic multilingual full-pipeline clinical-brief regressions
  for Latin, RTL, Indic and code-switched evidence, public surface/native packet
  parity, protected-span offset round trips and governed conflict refusals.
  Reports separate contract parity from unsupported language capabilities and
  unevaluated model quality. Accept unset optional replacement aliases without
  weakening populated-alias consistency checks (#3659).

- Added passive preliminary FHIR R4 clinical-brief documents in Python and
  OpenMedKit, preserving evidence commitments, citation order, digests and
  human-review limitations with closed-subset round trips, explicit conversion
  losses and final narrative/metadata privacy gates (#3658).
- Fixed-order clinical brief composition over explicitly reviewed synthetic
  evidence, with local generation, calibrated NLI integration, exact citations,
  rendered-packet privacy checks and value-free review/provenance output.

- Add opt-in cooperative clinical-brief cancellation and existing-budget deadlines,
  empty interruption outcomes, CLI/service parity, and native late-result guards.

- Add opt-in v1 explicit evidence bindings for paraphrased clinical brief claims,
  bounded local generation, traceable offsets and unchanged verification/privacy
  gates, with aligned OpenMedKit validation and synthetic offline tests (#3654).

- Add offline qualification of caller-supplied clinical NLI artifacts,
  separate development/held-out evaluation, digest-bound receipts and a
  drift-checked BriefContext callback; synthetic data never establishes
  clinical qualification (#3656).

- Added a local Journey-fact ClinicalBrief context provider with explicit review
  verification, source/fact/profile/calibration bindings, typed mapping refusals
  and offline Python, CLI, REST and MCP injection tests (#3652).

- Add the separately versioned reviewed-local clinical evidence contract and
  opt-in Python/OpenMedKit brief admission, with current source/review custody,
  digest-bound expiring receipts, typed refusals and synthetic offline fixtures
  (#3651). Existing evidence packets remain synthetic-only.

- Added immutable run-scoped agent tool catalog bindings, exact-version pinned
  dispatch, deterministic restore eligibility and content-free re-review outcomes
  for implementation, schema and side-effect drift (#3665).

- Added injected runtime clinical-agent authority revocation checks before
  sensitive reads, effects and recovery, with monotonic grant/ticket generations,
  descendant and approval invalidation, and content-free offline tests (#3664).
- Added guarded dispatch on the existing workflow executor, enforcing signed
  grants, purpose tickets, minimum-data projections, pinned tool identity and
  exact single-use approval, with content-free cancellation and uncertain-effect
  recovery outcomes through injected local providers (#3661).
- Add default-off agent effect admission, signed local transition receipts,
  independent rollback detection, emergency stop and fresh-enable CLI commands
  with synthetic approval/recovery safety controls (#3765).

- Add opt-in FHIR R4 server `$validate` preflight through an injected target-bound
  transport and opaque credential handle. Return controlled issue summaries and
  request digests; block errors and unavailable validation before application review.

- Add injected, bounded FHIR R4 write execution for existing conditional plans
  and assembled transactions. Bind exact wire details to consumed approval
  receipts, repeat local authorization and lineage gates, preserve predicates,
  version preconditions and idempotency keys, and require durable attempt
  reservations. Ambiguous outcomes require reconciliation without retry or
  automatic compensation (#3662).
- Added deterministic, bounded FHIR R4 transaction assembly for approved
  creates and updates, preserving conditional/version requests and recording
  value-free Provenance with exact canonical Bundle digests (#3771).
- Added offline FHIR write-origin labeling and provisional-status normalization
  for Observation, Condition and AllergyIntolerance, with exact-label rejection,
  role-gated attestation and value-free findings (#3766).
- Added offline FHIR write-reference scope verification against purpose-bound
  ticket selectors, injected non-compartment resolution, guarded preview
  dispatch, internal transaction/contained checks and value-free denials (#3764).

- Added opt-in private SQLite approval nonce claims shared across processes and
  restarts, fail-closed durable replay protection, and a compatible consumption
  store adapter for MCP consent receipts (#3763).

- Added an offline, synthetic governed clinical reference workflow covering
  approval, FHIR and OMOP effects, action evidence, replay, and recovery (#3196).
- Added metadata-only signed action ledgers and deterministic replay evidence,
  permanent circuit-breaker stops, cooperative resource budgets, and completed
  run invariant reports for governed agent runtimes (#2766, #2767, #2769, #2770,
  #3001). These contracts do not dispatch effects or replace adapter validation.
- Added local FHIR Subscription intake checkpoints with bounded deduplication,
  ordered claims, payload-free quarantine, and explicit gap replay (#2776).
- Added an offline Draft 2020-12 catalog for approval tokens and receipts,
  reviewer handoff packets, capability grant manifests and workflow recovery
  checkpoints and decisions, with local references, bounded fields, version,
  enum and digest drift tests (#3783).

- Add the offline agent governance self-check and `openmed agent self-check`
  command. Independently verify the actual schema catalog, bundled golden
  summaries, closed fields, outcomes, correlations, timing and commitments,
  returning deterministic value-free reports with negative controls.
- Include the existing MIT-licensed JSON Schema validator in the base install
  so the governance self-check needs no development extra. Keep the license
  inventory, SBOM closure and standalone manifest aligned with that dependency.
- Bundle seven metadata-only agent run-summary golden vectors with strict,
  offline validation of canonical JSON, Markdown digests and commitments (#3044).
- Export deterministic, import-light Draft 2020-12 JSON Schemas for public
  agent outcome, correlation, timing and run-summary records.
- Added the offline `openmed models slm-verify` command, which verifies a local
  clinical SLM package, probes explicitly requested capabilities against the
  declared metadata, and runs the memory preflight for an explicit device
  budget, with a value-free JSON report, stable CLI error codes, and no runtime
  import or network access (#3805).
- Added bundled Draft 2020-12 JSON Schemas for clinical brief audit and response
  records, evidence packets, NLI verification results and SDOH evidence reports,
  with a committed fingerprint snapshot, schema drift comparison, optional
  `jsonschema` validation and value-free contract tests (#3803).

### Changed

- Map reviewed brief profile fields to existing evidence-class budgets, bind
  value-free estimates into audit records and distinguish length overflow from
  unavailable local models. Export controlled summarizer errors and preserve
  their typed reason codes without private exception contexts. Use script-aware
  first-three-sentence boundaries for explicit comparison extraction; retain
  reviewed fact-coverage selection and native unloaded-model refusal
  (#3746, #3747, #3749, #3750).

- Select explicit extractive brief sentences by unique reviewed fact coverage,
  independent omission rules and existing length allocations. Preserve ordered
  citations and expose insufficient-budget/resource-limit diagnostics without
  partial output; retain the first-three-sentence comparison baseline (#3653).
  Recomputed synthetic summary reports retain missing-adjudication failures.

- Issue v2 human-approval tokens with signed key identifiers and issuance times,
  injected local key rotation, bounded lifetime/skew checks before nonce claims,
  and explicit v1 verification compatibility. Approval receipts now use a v2
  codes-and-digests-only schema; failure examples cover the migration (#3768).

### Interoperability

- Parse bounded R4 backport, R4B and R5 Subscription notification Bundles into
  value-free event metadata and sequence reconciliation findings. Keep control
  notifications out of new workflow events and require an authorized read for
  missing event content; no resources, credentials or identifiers are returned
  (#3772).

### Security

- Require patched pyasn1 0.6.5 in the optional `cloud` profile and frozen
  lockfile to address four ASN.1 decoder CPU-exhaustion advisories (#4372).
- Require patched OpenTelemetry API 1.45.1 in the optional `dev`, `otel` and
  `service` profiles and GitPython 3.2.1 in the `docs` profile, and lock
  patched virtualenv 21.14.13, Brotli 1.2.1 and graphql-core 3.2.12. A
  lock-only packaging override lifts Prefect 3.7's
  `packaging<26.3` cap so the lock keeps Airflow on patched 3.3.2; the base
  SDK's dependency set is unchanged.
- Refresh the service image's exact Debian forky pins for ca-certificates,
  liblzma5 and tzdata after the archive retired the previous versions.
- Renew the maintainer-reviewed exception for unpatched NLTK
  `CVE-2026-81726` in the universal lockfile through 2026-11-03. NLTK remains
  optional and absent from the core closure and service image. The exception
  rejects other packages or targets, any reported fix, and expiry; this is
  temporary risk acceptance, not remediation.
- Raise optional dependency floors to patched aiohttp 3.14.4, banks 2.5.1,
  Mako 1.4.2, multidict 6.9.1 and tinytag 2.3.0. Apply the same floors to
  published extras and the frozen lockfile, preserving AWQ's Linux-only
  boundary and the base SDK's dependency set.

- Require MCP 1.30 or newer for patched session handling in the optional
  MCP and development dependency profiles (#4221).

- Refresh explicitly configured SMART credentials through atomic injected custody,
  validate token type/lifetime/granted permission unions, rotate refresh secrets,
  and revoke uncertain or invalid refreshes with value-free findings. Bulk export
  now rejects invalid or insufficient token responses and expired dispatches
  (#3773).

- Align Python and OpenMedKit summary leakage guards for Unicode variants,
  unspaced scripts, short identifiers and recognized Hangul suffixes. Reuse
  detector normalization, retain value-free counts and source digests, and add
  shared synthetic brief/refusal parity controls (#3729).

- Registered MLX summarizers now require a provisioned, symlink-free package
  with a trusted manifest pin before model construction. Admission verifies
  every file, refuses undeclared members, and derives task support, context
  limits and quantization from digest-bound metadata. Package failures expose
  controlled reason codes; unprovisioned aliases fail closed without fallback.

- Confine OpenMedKit MLX manifest paths during download, cache inspection and
  local loading. Reject traversal and escaping symlinks with value-free errors,
  remove stale ready markers and confined partial writes on rejection, and retain
  root and nested tokenizer layouts (#3728).

- Restore service-container builds with matching exact Debian OpenSSL 3.6.5-1
  pins and retain lockfile SARIF diagnostics after image-build failures.

- Require Strawberry GraphQL 0.327.2 or newer in the optional service and
  development profiles to fix completed-subscription retention and awaitable
  permission-result handling (CVE-2026-107727 and CVE-2026-107728).

### Fixed

- Reject emails whose redacted headers cannot be serialized as clean MIME
  with `UnsupportedDocumentError` instead of an unhandled stdlib error. The
  rejection omits the stdlib error, which embeds raw header bytes.
- Handle decoding failures through both batch readers' per-file error paths,
  continue later files in permissive mode, and retain strict propagation
  without including decoder details in error reports (#4201).

- Read JSONL/NDJSON by physical file lines, preserving Unicode separators
  inside strings, blank-line handling, error-line numbering, and object-pair
  hooks (#4205).

- Require MCP Python SDK 1.30 or newer within the existing 1.x compatibility
  range to fix unbounded Streamable HTTP session retention (CVE-2026-59951).
  MCP remains optional; the base SDK dependency set is unchanged.

- Accept signed consent receipts through the real MCP call transport while
  retaining canonical argument schemas, bounded untrusted metadata, remote
  authorization and single-use verification (#4147).

- Report explicit CLI refusal and check outcomes, including cancelled briefs;
  inspect bounded local cache metadata and report summarizer package pin readiness
  without downloading artifacts or constructing models (#3755, #3759).

- Require review of empty cohort populations with value-free source coverage,
  explicit unknown counts, and typed warnings across saved runs, local
  DuckDB/Parquet resolution, and existing Journey reads. Read legacy saved
  executions without rewriting their immutable storage bytes (#3798).

- Screen FHIR narrative markup/entities and bounded UTF-8 attachments before
  agent dispatch, quarantine unsupported attachments, and replace FHIR key-name
  exemptions with coded-element paths and content-free offset findings (#3769).
- Normalize SMART v1 read/write/all permissions, wildcard resources, granular
  queries and non-clinical identity/launch/session scopes in offline scope
  audits. Compare constraints conservatively and report malformed input without
  echoing values; granular audit evidence contains only constraint digests (#3767).

- Remove DICOM overlay, curve and icon carriers recursively; refuse unprocessed
  encapsulated documents, expose truthful pixel-cleaning outcomes, and stage
  combined header/pixel processing before writing its final artifact (#3725).
- Apply the pinned DICOM 2026d Basic Profile catalog recursively, declare
  explicit retention/cleaning options with method codes, clean retained text
  through a caller detector, and replace identifying file metadata (#3727).
- Parse clinical and Journey ISO calendar timestamps through one explicit
  profile on every supported Python version. Reject basic, week-date, ordinal
  and compact-offset input with value-free errors while retaining supported
  extended values, caller timezone rules and golden digests.
- Run REST trusted-host, CORS and header-only authentication checks before
  request bodies are buffered or throttle tokens are spent. Preflights no
  longer need credentials, error responses keep CORS headers for allowed
  origins, and preflights allow `X-OpenMed-Priority` plus credential headers
  when authentication is enabled while exposing `X-Request-ID` and
  `Retry-After` (#3897).

- Honor per-call ONNX revision overrides before configured and default revisions
  (#3504).
- Retain service concurrency permits and drain tokens until timed-out model
  work actually finishes, including GraphQL and batched requests. Add a
  value-free orphaned-work gauge and bound parallel GraphQL resolver work
  without changing REST timeout envelopes. Drain and orphaned-work accounting
  also cover deployments without concurrency or rate limits (#3902).

- Omit unchecked PDF annotation appearances in both raster redaction paths;
  add explicit local detection of mapped annotation contents and appearances,
  fail-closed unsupported geometry, and value-free annotation reports (#3726).

- Route Thai and Hebrew to their native packs and fail closed on unsupported
  letter-bearing scripts unless an explicit fallback is configured (#3738).
- Share offset-safe decimal-digit and bidi-control normalization across both
  privacy APIs, fold Persian/Urdu keyboard variants for matching, and add seeded
  in-value bidi and native-digit robustness operators (#3739, #3741, #3742).
- Detect validated dotted/prefixed Gregorian dates and derive date shifting and
  surrogate order from the shared locale table (#3740, #3743).
- Redact additional HL7 v2 relative/prior identifiers with typed XAD surrogates,
  and C-CDA guardian, next-of-kin, informant and birthplace values; expose
  value-free coverage inventories for unmapped fields/elements (#3744, #3745).

- Remove quadratic suffix copying from list boundary construction (#3518).

- Treat eval-cache entries removed between lookup and read as cache misses,
  allowing recomputation (#3505).

- Confine service bulk paths to operator roots, restrict request-selected models,
  and enforce complete REST route and GraphQL field scopes before execution.
- Reject invalid JWT NumericDates, bound production token lifetimes, omit
  credentials from config serialization, and use private atomic config writes.
- Launch reference services with content-free structured access logs only.

### Release checks

- Synchronize Python, browser npm, Android, Swift demo, OpenAPI, standalone,
  Helm/operator and documentation version surfaces at 3.1.0. Update SDK
  candidate defaults to v3.1.0 and retain v3.0.0 as the API baseline.
- Reconcile the complete v3.0.0-to-master range, including changes accidentally
  recorded under the historical v3.0.0 section; preserve that released section
  as recorded by its immutable tag.

- Allow 60 minutes for the full CI pytest step after the Windows suite
  completed its tests at the former 45-minute boundary. Preserve full discovery,
  coverage, exit status and the bounded timeout contract.

- Coordinate the REST shedding fixture through the event loop instead of an
  additional blocking executor waiter. Retain the same response, privacy,
  admission and post-release latency assertions, and release its controlled
  worker on fixture failure.

- Classify exported `typing.Any` aliases consistently on Python 3.10 through
  3.13, without treating interpreter representation changes as removed APIs.
  Real changes from an alias to a class, callable or constant still fail the
  public API guard (#3770).

- Distinguish ordinary SDK PRs from version-changing release candidates using
  immutable base/head package metadata. Candidate PRs derive their stable
  baseline and migration guide from that boundary; explicit dispatches always
  evaluate all gates. Ordinary PRs produce a NOT_A_CANDIDATE scope receipt,
  never a READY report (#3770).

### Documentation

- Map direct FHIR/OpenMRS writes, OMOP persistence and transaction exports to
  their explicit authority, review and execution boundaries in a v3.0-to-v3.1
  migration guide with offline synthetic examples and marked fragments (#3785).

- Add a governed-agent lifecycle overview and organize existing authority,
  approval, write-back, evidence, recovery, evaluation and assurance guides
  into one navigation section while preserving their public URLs (#3784).
- Execute governed-agent Python documentation blocks offline with per-page
  synthetic context. Require explicit, content-bound exceptions for application
  adapter sketches, and fail on API drift or attempted external effects (#3795).

- Explain SDOH extraction, registered determinants, custom extractors and cue
  table loading with runnable offline synthetic examples and source-value limits.

- Document clinical brief trust boundaries across Python, CLI, REST, MCP and
  OpenMedKit, with existing mitigation tests and explicit residual risks;
  validate mitigation test links and source citations offline (#3752).

- Explain local summarizer/NLI configuration, pre-load artifact admission and
  reviewed brief context wiring with executable synthetic doubles and drift
  checks for every public backend error and brief refusal (#3751).

- Map v3.0 guarded clinical intelligence to source modules, guides and synthetic
  examples. Group clinical navigation by area and expose four previously
  unlisted guides, preserving page URLs and the existing Pages byte budgets.

## [3.0.0] - 2026-10-05

### Security and build fixes

- Require patched fsspec reference-template handling across affected optional
  profiles, align the frozen S3 adapter without overriding upstream bounds, and
  retain safe template interpolation with synthetic security regressions.
- Raise optional graph authorization and Beam MongoDB driver floors to their
  patched releases without overriding parent bounds. Upstream Beam MongoDB IO
  now requires MongoDB Server 4.4 or newer; the base SDK remains unaffected.
- Refresh the identical service-container UUID library pin to the available
  Debian revision without relaxing package verification or image scan gates.
- Align the Nix development shell with secured reference-template dependencies
  while retaining the upstream release archive's runnable tests.
- Reduce static API extraction work for private and unexported definitions,
  preserving public signatures and fingerprints, import-free operation and
  the existing performance gate.

### Added

- Offline synthetic clinical-brief walkthrough, golden pipeline test, explicit
  fixture-provider disclaimers and a recording script.
- OpenMedKit guarded clinical-brief packets, local Maple brief generation,
  native leakage/envelope/citation validation and shared Python wire fixtures.
- Fail-closed summary model-promotion gates and seeded, counts-only
  extractive/MLX benchmark evidence. Failed reports remain failed and do not
  qualify models; training and model publication are optional, separate from
  the library/SDK release.
- Aligned the published and scanned service-container runtime repairs, omitted
  unrelated desktop source trees, checked installed dependency consistency and
  removed the installer from the final runtime; no vulnerability waiver added.
- Guarded clinical-brief CLI, REST, MCP, Python and TypeScript interfaces with
  local review lookup, separate protected/audit CLI files and content-free logs.
- Fixed-order clinical brief composition over explicitly reviewed synthetic
  evidence, with local generation, calibrated NLI integration, exact citations,
  rendered-packet privacy checks and value-free review/provenance output.

- Added cache-only, registry-pinned MLX summarization with capability, memory,
  prompt-digest and source-token leakage guards. The deterministic CPU baseline
  now requires explicit `model="extractive"`; missing runtime or artifacts fail
  closed instead of silently changing backends (#3234).
- Added offline benchmark suite listing and description, explicit task metadata,
  and aggregate report comparison with missing-evidence and regression verdicts
  (#286).

- Added a Polish (`pl`) PII language pack with native locale surrogates,
  validated PESEL handling, date, phone, address, and postcode patterns, and
  synthetic offset and zero-leakage regression fixtures (#294).
- Added deterministic citation minimality checks for guarded atomic claims,
  with opaque offset-only reports, token counts, explicit context budgets, and
  human-review flags (#2742).
- Added deterministic claim-level citation support metrics with optional
  clinician adjudication, privacy-safe orphan and unused-evidence counts, and
  synthetic offline regression coverage (#2754).
- Added deterministic de-identification-aware citation boundary validation
  with post-redaction digest binding, replacement-boundary rejection, and
  value-free review reports (#2741).
- Added a deterministic, local unsupported-claim rate for clinical summaries,
  with four-state scoring, per-claim-class bootstrap intervals, aggregate-only
  reports, and synthetic offline regression coverage (#2749).
- Added deterministic, value-free guarded clinical-output provenance manifests
  with input/evidence drift detection, model and policy fingerprints, and
  contiguous human-review transitions (#2578).
- Added an offline clinical NLI sequence-classifier adapter for pinned PyTorch
  and ONNX artifacts with explicit class mapping, calibrated abstention, and
  structured contradiction prechecks (#3235).

- Added deterministic, domain-separated SHA-256 commitments for validated
  agent run summaries, with constant-time categorical verification, stable
  golden vectors, and value-free malformed-input handling (#3039).
- Added domain-separated, metadata-only fingerprints for validated federated
  update schemas, with constant-time schema comparison (#3055).
- Added deterministic, metadata-only multimodal processing summary differences
  with signed aggregate deltas and sorted input/output digest changes (#3052).
- Added deterministic, aggregate-only review-yield metrics for guarded clinical
  relation candidates, with accepted, corrected, rejected, duplicate, and
  deferred outcomes by relation class (#2753).
- Added assertion-aware FHIR R4 `AllergyIntolerance`, `Immunization`, and
  `Encounter` exporters with RxNorm, SNOMED CT, and CVX coding support.
- Added immutable, versioned longitudinal Journey contracts for clinical
  artifacts, evidence locators, facts, conflicts, resolution events, and
  dataset snapshots, including deterministic JSON, bundled schemas, and
  derivation-graph validation (#3320).
- Added durable local Journey storage with content-addressed artifact bytes,
  append-only SQLite metadata and fact history, atomic graph transactions,
  typed outcomes, deterministic migrations, integrity checks, and
  point-in-time reads (#3321).
- Added backend-neutral Journey storage composition, PostgreSQL metadata parity,
  transactional migration recovery, and allowlisted content-addressed object
  namespaces with local-only defaults (#3322).
- Added replay-safe ingestion jobs with versioned manifests, exclusive leases,
  gap-safe checkpoints, value-free retries, explicit cancellation, quarantine
  promotion, SQLite and PostgreSQL ledgers, and restart recovery tests (#3323).
- Added physically separated identified and de-identified projection stores,
  capability-scoped transform vault access, purpose and consent policy gates,
  cache revocation, and durable value-free access auditing (#3324).
- Added conservative patient and encounter identity resolution with opaque
  source keys, deterministic exact links, review-isolated candidate plugins,
  transactional merge and split decisions, and durable provenance (#3325).
- Added offline structured-evidence adapters for text, existing document
  results, FHIR R4, HL7 v2, CDA R2, CSV, and XLSX with exact coordinates,
  parser provenance, bounded quarantine, and value-free results (#3326).
- Added a versioned clinical model-pack contract and local-only task router with
  pinned artifact integrity, license and quantization gates, explicit runtime
  capability outcomes, and deterministic fallbacks (#3328).
- Added model-independent clinical-fact normalization across extraction,
  assertion, temporality, relation, medication, laboratory, observation, and
  social-determinant outputs with evidence and derivation gates (#3330).
- Added a local-first ingestion-to-fact orchestrator with versioned stage
  manifests, value-free derivation edges, exact replay, descendant-only
  reprocessing, typed quarantine, and atomic Journey writes across five
  synthetic structured source formats (#3327).
- Added deterministic terminology resolution cascades with versioned mapping
  provenance, explicit ambiguous and unmapped outcomes, an append-only local
  review queue, opt-in local semantic candidates, and value-free coverage
  summaries (#3331).
- Added evidence-preserving fact deduplication, dimension-specific conflict
  sets, versioned policy and human resolutions, append-only correction history,
  guarded review packets, and counts-only queue SLA summaries (#3332).
- Added paginated point-in-time longitudinal journey views with typed patient,
  encounter, time, event, status, source, and review filters; complete immutable
  provenance drill-down; correction-aware state; and a value-free timeline
  graph (#3333).
- Added versioned PDF, OCR, image, and DICOM evidence coordinates with
  invertible rotation, crop, and scale chains; exact source-space round trips;
  explicit DICOM tag provenance; and typed quarantine behavior (#3334).
- Added a reproducible four-task Journey specialist pack with pinned low-cost
  encoder/span recipes, deterministic offline split manifests, a hard shared
  USD 1,000 GPU ledger, frozen-holdout calibration and failure slices,
  quantized-delta gates, model cards, and fail-closed promotion fallback
  (#3329).
- Added deterministic projection of resolved clinical facts into versioned
  OMOP 5.4 person, visit, note, condition, drug, procedure, measurement,
  observation, and source-to-concept tables with explicit concept-0 outcomes,
  evidence custody, correction-aware replacement, retained ETL lineage,
  vocabulary-license gates, and split-leakage protection (#3335).
- Added an optional OMOP 5.4 quality bridge with digest-bound local and
  caller-injected remote adapters, signed aggregate conformance, completeness,
  and plausibility reports, typed non-success states, and reproducible
  reconciliation against a frozen synthetic reference projection (#3336).
- Added provenance-preserving FHIR R4 round trips for Journey facts and
  resolution events, byte-stable cohort-definition exchange with snapshot and
  criterion custody, explicit conversion-loss reports, and an optional
  digest-bound out-of-process cohort service bridge (#3337).
- Added immutable saved-cohort definition versions and execution manifests,
  deterministic point-in-time reruns, four-state membership with criterion and
  time-window evidence, opaque-key workflow explanations, local append-only
  persistence, and vocabulary-license boundaries (#3338).
- Added governed dataset snapshots from saved cohorts and ingestion jobs with
  deterministic JSONL, annotation, and Parquet artifacts; fail-closed split and
  distribution gates; license custody; and separately authorized, audited
  identified exports (#3339).
- Added content-addressed clinical registry definitions, evidence-bound cases,
  owner-scoped assignments, non-skippable review and adjudication, correction
  history, counts-only queue summaries, and policy-bound value-free exports
  (#3341).
- Added deterministic native clinical measures and pinned optional CQL/ELM JSON
  evaluator bridges with explicit population, unknown, error, evidence,
  value-set, time-window, trace, aggregate-summary, and drift contracts (#3342).
- Added evidence-bound met, open, not-applicable, and insufficient-data care-gap
  states with conservative missing-data behavior, mandatory unresolved-input
  review, immutable corrections, and versioned history (#3343).
- Added opt-in public clinical-trial metadata synchronization with immutable
  study versions, source and cache integrity checks, typed drift failures,
  deterministic incremental updates, and offline metadata queries (#3344).
- Added deterministic public trial-criteria parsing, local candidate reranking,
  five-state evidence-bound criterion evaluation, value-free review packets,
  fail-closed aggregate matching, and a provenance-bound benchmark (#3345).
- Added opt-in public adverse-event ingestion, report-level PRR and ROR
  calculations, explicit count suppression, immutable dataset/filter/policy
  provenance, and separately typed chart-level suspected relations (#3346).
- Added an evidence-grounded patient and cohort query planner with closed
  read-only tool calls, bounded SQL guards, snapshot citations, access receipts,
  explicit abstention states, and inert prompt-injection boundaries (#3347).
- Added a single versioned Journey resource contract across Python, REST,
  GraphQL, and bounded read-only SQL, including cursor pagination,
  namespace/purpose/field policy, typed non-success states, generated schema
  snapshots, and client parity (#3348).
- Added deterministic half-open window planning for offline streaming
  audio, with integer-millisecond offsets, real per-window overlap,
  keep/merge/drop tail policies, arithmetic window-count bounds, and
  value-free rejection of boolean, negative and overflowing input (#3005).
- Added decoded-memory planning for multimodal batches: estimates image,
  DICOM, and audio memory from validated manifests and an explicit
  caller-supplied factor policy, then accepts, splits into ordered batches,
  or rejects against an inclusive byte budget with per-batch overhead. Missing
  factors or geometry, including PDF page counts, stay unevaluable, and
  saturating 64-bit arithmetic never yields an accept (#3091).
- Added a bounded, dependency-free PDF page geometry preflight that reads the
  version, page count, and inherited media box, crop box, and rotation for
  each page, including FlateDecode object streams, and reports numbers and
  stable reason codes only while rejecting encrypted or over-limit files
  (#3088).
- Added a metadata-only image orientation preflight that compares all eight
  EXIF orientations with declared mirror and rotation transforms and optional
  dimensions, returning aligned, transform-required, ambiguous, or invalid
  verdicts with stable reason codes and deterministic JSON (#3090).
- Added deterministic, privacy-safe diffs of agent run summaries with sorted
  added and removed workflow identifiers and artifact digests, signed outcome,
  tool-call, and duration deltas, and byte-stable JSON and Markdown output
  (#3040).
- Added offline lifetime and audience validation for agent capability
  grants, with caller-supplied evaluation instants, symmetric clock-skew
  tolerance, an optional lifetime ceiling, ordered reason codes, and
  byte-stable reports that carry no grant payload (#3080).
- Added PHI-safe categorical error envelopes for agent execution, mapping
  the documented public failure classes onto stable codes, validated
  class/stage combinations and derived retryability, with no free-text
  field and no exception message, argument or traceback retained (#2995).
- Added a closed allowlist contract for agent event attributes covering
  correlation and governance identifiers, execution stages, outcome codes,
  digests, bounded counts, durations and flags, with a distinct
  sensitive-key refusal that never echoes the submitted key (#2994).
- Added deterministic page batching for document inference, planning
  ordered half-open page ranges under page-count and per-batch pixel
  budgets with reject or isolate oversize policies, exact gap-free
  partitioning, and value-free bound and overflow checks (#3048).
- Added bounded classic TIFF header preflight for both byte orders, with an
  allowlisted first-IFD tag set, overflow-checked counts, offset bounds and
  cycle detection inside a loaded prefix, value-free errors, and synthetic
  plus Pillow-written file-level regression tests (#3046).
- Added immutable local ASR input profiles and a metadata-only
  compatibility check over privacy-safe WAV headers, returning compatible,
  resample, downmix, review or incompatible with ordered reason codes and
  closed, bounded, sorted-unique profile validation (#3050).
- Added bounded PNG IHDR and JPEG frame-header geometry preflight with
  CRC and length validation, a marker scan bounded by fill, marker-count
  and byte budgets, value-free errors, and synthetic plus Pillow-written
  file-level regression tests (#3008).
- Added deterministic dependency validation and topological ordering for
  agent action graphs, with identifier-only nodes, categorical duplicate,
  dangling, self-edge and cycle findings, and documented lexicographic
  tie-breaking that makes the order independent of input order (#2996).
- Added deterministic, metadata-only validation of append-only agent run
  event sequences with duplicate, gap, ordering, cross-run and
  post-terminal findings, stable finding order, and byte-stable JSON
  reports that never accept or echo event payloads (#2997).
- Added content-free audio format distribution summaries with validated
  channel, sample-rate, bit-depth, duration-bucket, and format categories,
  small-cell suppression, and deterministic sorting, with synthetic golden
  regression tests (#3093).
- Added content-free frame-sampling manifests for clinical video with strict
  monotonicity, bounds, declared-strategy validation, and a recomputed coverage
  digest, with synthetic regression tests (#3092).
- Added deterministic SPDX identifier normalization for synthetic lineage with a
  committed permissive allowlist, deprecated-alias mapping, LicenseRef support,
  and stable unknown and malformed outcomes, with synthetic regression tests
  (#3120).
- Added deterministic, allocation-free audio resampling plans with reduced
  rational rates, floor, nearest-even, and ceiling rounding policies,
  exact or rounded status, overflow-checked arithmetic, and an optional
  duration-error tolerance, with synthetic regression tests (#3049).
- Added allocation-safe image geometry derivation with checked pixel counts,
  reduced aspect ratios, orientation classes, and overflow-checked optional memory
  estimates from validated dimensions, with synthetic regression tests (#3047).
- Added Unicode whitespace regression coverage for vital-sign parsing and fixed the
  cases it found: non-breaking, narrow, thin, and other Unicode spaces inside labels
  such as `oxygen saturation` no longer turn a vital sign into `unknown`, and units
  such as `mm Hg` match their ASCII spelling (#3106).
- Added `serialize_measurement_trends`, compact JSON for measurement trends that is
  byte-identical for equivalent input orderings and rejects non-finite derived values,
  with golden fixtures for ordered, mixed, unknown, and incomparable trends. Points
  tied on one timepoint are now ordered by value instead of input position (#3107).
- Added a synthetic local-extension example and documentation page for the
  status vocabulary, covering an explicit local path, provenance validation,
  and a duplicate-cue guard (#3108).

### Changed

- Training and new-checkpoint publication are optional research, without a
  library-release milestone or feature-blocking relationship. SDK readiness
  verifies retained artifacts and pointers separately from model promotion.
- Align active Python, npm, Android, Swift demo and Helm version surfaces at
  3.0.0. Document grounding and GraphQL migrations for the major release, and
  include Journey and clinical-brief golden coverage in SDK readiness evidence.
- Clinical NLI now fails closed when no released local checkpoint is registered;
  lexical verification requires `backend="heuristic"`, and results expose
  value-free four-state metadata instead of source or claim text (#3235).

- Reject non-positive bootstrap sample counts and invalid alpha probabilities before
  producing a confidence interval.
- Release an interrupted circuit-breaker recovery probe only when its ownership
  token still matches, preserving health evidence.
- Raise typed client errors for unfollowed non-2xx responses, including redirects in
  JSON and streaming requests.
- Keep load-test clients connected through final response bodies and count
  incomplete responses as failures.
- Align grounding-index recall references, queries and report metadata with the
  selected vocabulary systems.
- Grow the dense alias search budget when duplicate aliases would hide available
  distinct concepts.
- Allow model loading when optional architecture metadata is absent or empty; retain
  advisory warnings and normal factory failures.
- Accept source-aligned literal hash tokens in space-delimited CoNLL rows without
  displacing ordinary hash comments.
- Reject non-finite numeric keep-alive durations and conversion overflow while
  preserving explicit expiry opt-out aliases.
- Return the result-cache instance selected under the global lock so concurrent
  capacity changes cannot replace a caller's return value.
- Preserve already-qualified OpenMed logger names so module-level logging
  configuration applies without a duplicated openmed namespace.
- Close newly created Pulsar clients when subscription or adapter setup
  fails, preserving the setup error and successful caller ownership.
- Clean up temporary evaluation reports after failed writes, closes, or
  publication without masking the original error or replacing an existing report.
- Measure awaited coroutine execution in the profiling decorator, preserving
  coroutine identity and recording elapsed time on failure or cancellation.
- Scope shared tokenizer cache entries to loader identity, including bound
  methods, so different loader implementations cannot share the wrong tokenizer.
- Canonical span hashes, pipeline audit-record hashes, and trace pseudonyms now
  use private random HMAC keys by default. Reuse a pipeline or redactor instance,
  or supply the same non-empty private key, when stable hashes across calls are
  required. Web and React Native calls also accept explicit keys for this purpose.
  Empty explicit keys are rejected; redaction labels and offsets are unchanged.
- GitHub Actions are pinned to immutable commits, enforced by CI, and container
  publishing permissions are limited to the publish job.
- Require Torch 2.13.0 or newer in optional model extras and current runtime
  recipes to address checkpoint/native-operation vulnerabilities. Torch remains
  absent from the base SDK; deployments must requalify platform and converter
  compatibility. Separate optional dependency findings are not waived.
- Make the Swift clinical-document GLiNER characterization explicitly opt-in
  through `OPENMED_GLINER_SPAN_ARTIFACT`, matching other local model smoke tests.
  SDK tests no longer silently select an unrelated home-cache model; clinical
  coverage assertions and thresholds remain unchanged.
- Require patched Banks, Datasets, HTTP/2 and OAuthlib dependencies only in the
  affected optional integrations, with matching lock constraints and regression
  checks; the base dependency set is unchanged. OAuthlib 4 removes deprecated
  JSONP revocation support and changes server-side grant validation ordering.

### Fixed
- Reuse Windows process-memory API types and bindings during streaming-table
  RSS sampling so the sampler does not retain a new ctypes pointer type per
  batch. Actual current-memory readings and unchanged overflow limits remain
  enforced, including the 16 MiB large-file regression.
- Require patched PyJWT versions in the locked dependency graph and bound CI
  tests with per-test timeout diagnostics rather than six-hour silent hangs.
- Continue optional dependency diagnostics when a module raises during import,
  recording the failure in the report (#3500).
- Reject unsupported RequestBudget mapping keys instead of silently ignoring
  misspelled limits (#3509).
- Preserve hash characters inside quoted configuration values while stripping
  trailing comments (#3502).
- Strip BIO prefixes only at label beginnings, preserving interior labels such as
  HLA-B-27 (#3503).
- Preserve tokenizer-provided subword offsets from any standard `Mapping`
  output when projecting token labels, keeping the absent-offset fallback (#3561).
- Key GLiNER model cache entries by requested device so a cached instance is not
  moved under a later caller (#3501).

- Include breaking commits with unmapped types in release notes.
- Hash dataset files with bounded memory (#3510).
- Report non-object catalog JSONL rows through the normal coherence diagnostic
  path with physical line numbers, without exposing row values or paths (#3562).
- Respect explicitly empty gold annotations (#3511).
- Reject missing requested splits in named CMeEE directories before loading
  another split, while preserving explicit-file and generic-directory use (#3563).
- Load prefetched Hugging Face models from the standard cache during offline
  inference, including Transformers 5.x pipeline and component loading (#1983).
- Validate calibration targets as booleans or numeric zero/one, including
  aliases, instead of treating non-empty strings as positive labels (#3568).
- Reject non-integer sharding counts before reading documents.
- Include ranked grounding alternatives in MedMentions top-k accuracy without
  crediting withheld selections or turning abstentions into predictions (#3569).
- Reject overlapping sibling items at nested list levels.
- Require strict decoder validation before auto-detecting ISCII, preserving
  malformed Latin-1 strings through privacy preprocessing instead of raising
  or partially rewriting the input (#3242).
- Keep zero-length spans empty when converting legacy encoding offsets (#3507).

## [2.5.0] - 2026-09-14

OpenMed 2.5 adds clinical privacy and extraction previews, local privacy
and audit controls, FHIR and OMOP validation, bounded multimodal intake,
and registry and training orchestration. This release compares against v2.3.0;
there is no intervening v2.4.0 tag. See the
[release notes](docs/release/v2.5.0.md) and
[migration guide](docs/migration/2.3-to-2.5.md).

### Added

- Added deterministic, privacy-safe directionality validation for guarded
  causal, treatment, procedure-indication, and medication-indication relations,
  with typed fail-closed endpoint and direction errors (#2737).
- Added deterministic, local unit-dimension compatibility checks for dose, rate,
  concentration, and laboratory relation candidates, with explicit review
  findings for incompatible or unknown units and value-free reports (#2738).
- Added deterministic, offline SDOH negated-need resolution with
  determinant-specific assertion scope, value-free provenance, and human
  review for double-negated, contradictory, and uncertain findings (#2731).
- Added deterministic, value-free SDOH experiencer classification and patient-level
  filtering for patient, household, family, and unknown evidence with reviewable
  offset provenance (#2724).
- Added duplicate-cue validation for status vocabularies: cues that collide after the
  existing Unicode, case, and whitespace normalization are rejected on load, both
  within one status and across statuses, with value-free errors (#3104).
- Added duplicate and conflicting sense validation for abbreviation inventories: equivalent
  candidates, short forms that normalize together, and repeated JSON keys now fail on load
  instead of being silently dropped, and one long form under distinct semantic types is kept
  as separate alternatives when a local inventory is merged (#3105).
- Added a functional-status zero-shot NER domain with ADL, assistance, mobility,
  functional-scale, assistive-device, and cognitive-status labels, synthetic
  span fixtures, and offline per-label coverage reporting (#911).
- Added complete detection of bounded German postal-address fields and fragment
  protection inside known clinical phrases, with person-name counterexamples
  and independent mask/remove/replace regression checks.
- Added preview clinical-preserving privacy processing with explicit language,
  category and role controls, full-document ONNX tensor batching, bounded
  cancellation and per-document review status. Clinical protection, source
  offsets and output policy remain consistent across the safety sweep.
- Added German clinical context, temporal and quantity extraction regressions,
  memory-streamed Tesseract OCR and PDF reading-order/redaction checks. These
  preview capabilities require independent task and language qualification.
- Added deterministic schema compatibility evaluation for versioned agent
  artifacts with closed outcomes, stable reason codes, caller-declared ranges,
  fail-closed unknown kinds, and strict SemVer 2.0 precedence (#3000).
- Added bounded BMP CORE/INFO header geometry preflight with explicit limits,
  value-free errors, and synthetic file-level regression tests (#3114).
- Added bounded GIF logical-screen and bounded global-color-table preflight with explicit limits,
  value-free errors, and synthetic file-level regression tests (#3115).
- Added tiny RF64 refusal fixtures that pin WAV envelope rejection, short-read
  boundaries, and stream restoration without changing the parser (#3117).
- Added bounded VP8, VP8L, and VP8X WebP geometry preflight with explicit limits,
  value-free errors, and synthetic file-level regression tests (#3116).
- Added structural locale normalization and explicit alias duplicate/unsupported-format checks
  with synthetic file-level regression fixtures (#3119).

- Added a privacy-safe multimodal preflight report (`preflight_asset`) that
  runs manifest validation, bounded media-type detection, modality profile
  checks, limit-profile evaluation, and a bounded digest pass in a fixed order
  and returns one accept-or-abstain `PreflightReport` with ordered, allowlisted
  findings, a preflight `AbstentionRecord`, and byte-stable JSON; unevaluable
  checks, including a PDF's pixel rules, abstain rather than accept (#2980).
- Added immutable pre-decode limit profiles for multimodal assets (`MOBILE_V1`,
  `DESKTOP_V1`) with inclusive ceilings for bytes, pages, pixels per unit, total
  pixels, frames, and audio duration, evaluated over the privacy-safe asset
  manifest into deterministic `LimitFinding` records; unevaluable rules,
  including a PDF's pixel rules, are reported as `insufficient_metadata` rather
  than assumed safe (#2956).
- Added an exact schema version and strict, bounded dictionary and JSON parsers
  for privacy-safe agent run summaries, including duplicate-field, non-finite
  number, unknown-field, and unsupported-version rejection (#3038).
- Added strict, content-free multimodal provider result envelopes with bounded
  counts and timing, deterministic serialization, and value-free failures (#3006).
- Added an optional Snowpark adapter and generated Python UDF SQL for
  in-warehouse text de-identification with lazy dependency loading, compatible
  Snowpark registration, and escaped SQL literals (#2369).
- Added an immutable, provenance-aware local terminology cache keyed by exact
  vocabulary releases, with deterministic response fingerprints, stale-release
  refusal, response-free reports, and bounded value-free validation (#2400).
- Added a bounded, deterministic, offline policy-migration checker with
  fail-closed schema and protection-type changes, privacy-safe reports, and a
  report-bound human acknowledgement gate for weakening changes (#2407).
- Added an in-memory no-PHI telemetry exporter with closed counter families,
  bounded dimensions and totals, atomic event validation, exception-type-only
  categorization, deterministic JSON and Prometheus rendering, and no
  mandatory network transport (#2414).
- Added a bounded, deterministic tabular re-identification risk report with
  aggregate-only JSON and Markdown renderers, immutable report state,
  fail-closed consistency checks, and locally derived threshold outcomes
  (#2411).
- Added a deterministic local pre-push privacy scanner that checks every new
  commit blob for direct identifiers, secrets, and sensitive structured fields;
  emits value-free reports; supports narrowly versioned synthetic-fixture
  allowlists; and installs atomically while preserving existing hooks (#2298).
- Added a versioned, bounded privacy policy-as-data schema for jurisdiction,
  recall floors, de-identification actions, surrogate strategy, and
  privacy-safe audit retention, with deterministic local-only loading,
  strict duplicate and alias handling, and value-free validation failures
  (#2406).
- Added a bounded, thread-safe privacy budget ledger for named aggregate
  release contexts with atomic epsilon/delta charging, counts-only evidence,
  immutable configuration views, and value-free failures (#2410).
- Added caller-owned HMAC-SHA256 audit-report key rotation with bounded key
  material, key-ID based current and retained-key verification, canonical
  mapping checks, fail-closed provider handling, and value-free failures
  (#2408).
- Added a bounded, deterministic minimum-necessary structured field selector
  with caller-declared purpose mappings, policy allowlists and denylists,
  fail-closed unknown declarations, value-free decision explanations, and
  projection restricted to selector-approved fields (#2412).
- Added a bounded, counts-only audit-artifact retention planner with explicit
  disposition rules, deletion evidence, remaining-set verification, strict
  input fields, and fail-closed future timestamps (#2409).
- Added a deterministic, offline CycloneDX 1.6 evidence generator for the base
  runtime dependency closure, with source and manifest hashes, bounded local
  inputs, atomic output, and no embedded URLs or build paths (#2416).
- Added a deterministic offline dependency risk report that correlates local
  locked versions with caller-supplied advisory snapshots, emits bounded
  value-free risk summaries, and performs no package-manager or network calls
  (#2417).
- Added deterministic counts-only trace privacy audit artifacts with canonical
  policy and file hashes, immutable category counts, value-free JSON and
  Markdown renderings, stable file fingerprinting, and private atomic writes
  (#2302).
- Added deterministic, PHI-free local release compute, cost, energy, and
  carbon tracking with orchestrator-linked stage timings, per-run and rolling
  budget verdicts, family/tier/workload breakdowns, optional advisory queue
  throttling, and hash-verified ledger replay (#1244).
- Added a bounded, deterministic nested-resource redaction contract with
  explicit scalar paths and actions, stable arrays and identifiers, closed
  policy validation, and raw-value-free reports and failures (#2413).
- Added declarative field-level FHIR and OMOP de-identification policies with
  fail-closed identifier handling, patient-consistent date shifting, schema
  linting, CSV/Parquet support, and resumable FHIR NDJSON integration (#2187).
- Added the canonical grounded-span `to_fhir()` facade with label-driven
  Condition, Observation, MedicationStatement, and Procedure dispatch,
  deterministic Bundle assembly, PHI-free exported/unmapped label counts, and
  graceful skipping for labels without an exporter. The facade remains the
  same callable as the established grounded exporter and never synthesizes a
  Patient resource.
- Added a deterministic, local key-custody metadata validator for synthetic
  signing and surrogate workflows, with lifecycle transition checks,
  purpose/algorithm compatibility, digest-only reports, and fail-closed
  rejection of bytes, secret-like, or unknown fields (#2648).
- Added bounded local deletion verification for fingerprinted sensitive
  artifacts, with symlink, alias, and hard-link refusal, independent recovery
  copies, commit-stage rollback, and counts-only evidence (#2418).

- Added a bounded, manifest-driven deletion impact planner with deterministic
  counts-only reports, reverse-dependency analysis, ownership checks, and
  explicit plan-bound confirmation before injected local execution (#2529).
- Added a deterministic, offline OMOP cohort export validator for key,
  relationship, vocabulary, and NOTE/NOTE_NLP provenance invariants, with
  aggregate counts and content-derived row fingerprints instead of source
  values (#2402).
- Added a bounded, deterministic FHIR R5 Bundle round-trip fidelity diff with
  stable entry matching, explicit serializer-difference declarations, and
  value-free reports containing structural paths, types, and SHA-256 digests
  (#2401).
- Added bounded, deterministic structured access reviews that compare workflow
  read and export declarations with resource schemas and deny policies while
  keeping schema values out of JSON, Markdown, and validation failures (#2419).
- Added bounded, policy-aware diffs for aggregate redaction summaries, with
  closed value-free inputs, deterministic policy fingerprints, and structured
  action, category, and count changes (#2426).
- Added bounded privacy-policy composition with explicit scope-overrides,
  deterministic scope precedence and inheritance, and validated value-free
  decision traces (#2522).
- Added a bounded, metadata-only synthetic privacy regression corpus manifest
  with deterministic fixture hashes, policy and severity coverage validation,
  immutable invariants, and atomic local persistence (#2420).
- Added a bounded, local evidence-bundle integrity verifier with file and
  manifest hashes, policy and provenance checks, and value-free reports
  (#2427).
- Added a bounded tabular schema-drift privacy gate with counts-only evidence,
  conservative stable-ID matching, and release blocking for unsafe role or
  structural drift (#2524).
- Added a bounded, deterministic referential-integrity auditor for surrogate
  maps with cardinality, collision, orphan, and cross-table consistency checks,
  closed input schemas, and counts-only value-free reports (#2538).
- Added a bounded, deterministic nested structured-redaction idempotence checker
  for comparing shape, action, surrogate, policy, and count evidence across
  synthetic FHIR- and OMOP-shaped passes without retaining protected values
  (#2523).
- Added a bounded, offline privacy evidence replay verifier with counts-only
  synthetic manifests, stable policy/environment/result fingerprints, and
  privacy-safe schema, environment, policy, and result drift reports (#2527).
- Added an offline manifest-coherence regenerator and CI drift gate for the
  runtime model registry, PII language defaults, governed README counts,
  registry model cards, and generated model and benchmark documentation (#77).
- Added deterministic agent action phases with an explicit reviewed resume
  path, terminal boundaries, and payload-free transition validation (#2998).
- Added exact OMOP CDM v5.4 `visit_occurrence`, `observation_period`, and
  `note_nlp` exporters with deterministic local keys, bounded clinical dates,
  source offsets, and assertion-derived NLP term fields (#2360).
- Added exact OMOP CDM v5.4 `measurement` and `procedure_occurrence` row
  exporters with shared Athena concept resolution, deterministic unmapped
  fallback, and preservation of numeric lab values, units, and ranges (#275).
- Added dependency-free US Core 9.0.0 conformance checks for exported
  Condition, laboratory Observation, MedicationRequest, and
  AllergyIntolerance resources, including base-R4-first validation,
  must-support warnings, required-binding errors, canonical profile resolution,
  and compact CC0 constraint metadata (#2366).
- Completed the synthetic grounding/export conformance suite with fail-closed
  out-of-process HL7 FHIR R4 validation, an official-validator malformed
  resource negative control, expanded ACHILLES-style OMOP column/key/reference
  checks, and paired JSON/Markdown `BenchmarkReport` artifacts (#2359).
- Added a versioned federated update metadata envelope with coordinator-owned
  parameter expectations, bounded exact shape arithmetic, deterministic JSON,
  clipping declarations, and value-free rejection of unknown or identifying
  fields (#3010).
- Added typed, canonical governance identifiers for capabilities, purposes,
  policies, workflows, and tools, with shared validation and value-free
  diagnostics (#3042).
- Added a versioned no-PHI exception taxonomy for telemetry and audit records,
  with owner-free approval metadata, bounded digest-only evidence, explicit UTC
  expiry checks, deterministic serialization, and value-free validation
  failures (#2528).
- Added a bounded, deterministic audit-envelope parser with redacted payload
  metadata, canonical fingerprints, strict schema and signature validation,
  and value-free diagnostics (#2594).
- Added a deterministic, local-only privacy exception budget gate that counts
  bounded synthetic waiver metadata by severity, scope, expiry, and policy
  fingerprint, failing closed on exceeded or unbounded exceptions (#2591).

- Added local, deterministic FHIR ValueSet expansion over caller-loaded free
  vocabulary snapshots plus explicit FHIR `$expand` and ECL delegation to a
  caller-supplied terminology endpoint. Results include versioned provenance;
  caching is user-controlled, and restricted member codes are never persisted
  without a second explicit policy opt-in (#926).
- Added closed, versioned federated aggregate metric envelopes with finite
  clipping bounds, minimum-group suppression, coarse participant bands,
  controlled privacy mechanisms, confidence intervals, deterministic JSON,
  and value-free rejection of client-level or unknown fields (#3011).
- Added dependency-free base FHIR R4 structural validation for eight exported
  clinical resource types, including deterministic structured findings,
  cardinality and primitive datatype checks, fixed required bindings, Bundle
  aggregation, and a compact CC0-derived constraint table (#2364).
- Added typed, 128-bit opaque correlation identifiers for agent runs and
  actions, with strict kind-aware parsing, deterministic metadata-only JSON,
  parent-action validation, and value-free failures (#2973).
- Added strict, content-free agent artifact references with opaque identifiers,
  a closed artifact-kind vocabulary, versioned schema IDs, digest and size
  metadata, deterministic JSON, and value-free validation failures, including
  oversized integers and deeply nested JSON (#2999).
- Added a conservative, deterministic FHIR DiagnosticReport exporter with
  R4/R5 union allowlisting (32-field), explicit `unknown` status, type-gated
  scalars and Reference normalization, `effective[x]` mutual exclusivity,
  deep-copy evidence preservation, field-name-only value-free errors, and
  no network or clock dependency (#2566).
- Added privacy-safe multimodal asset batches with opaque batch identifiers,
  canonical asset ordering, duplicate identifier and digest detection, a
  bounded asset count, derived byte, page, frame, and duration totals, and
  sorted value-free findings for invalid, oversized, overflowing, or
  inconsistent batches (#3002).
- Rekeyed the committed model-registry state to schema v2: sparse
  `family::tier::format` release-channel slots (the `baseline_key`
  convention shared by `gates/baseline.json`, `gates/rollout_state.json`,
  and the release ledger), created only by coordinate-matched RELEASABLE
  promotions, with assigned per-slot SemVer that is validated as stored
  state and never recomputed from repo-id version tokens. Ships a
  fail-closed one-time v1 migration (`registry_ctl.py migrate`) that maps
  pointers through committed baseline coordinate evidence and leaves the
  file unchanged on any ambiguity (#1804).

### Security

- Added a local session-end hook that transactionally scrubs completed JSON and
  JSONL traces with value-free failure reports and concurrent-change checks
  (#2300).
- Added deterministic authenticated encryption for reversible surrogate
  mappings, with caller-owned keys, owner-only atomic persistence, and
  value-free failures (#2293).
- Added a fail-closed local dataset-upload privacy guard with block and
  redact-to-staging modes, privacy-safe reports, and private atomic staging
  files (#2297).
- Added a reusable offline CI privacy scanner with explicit scan paths,
  non-transitive synthetic-fixture allowlists, counts-only reports, and atomic
  report writes (#2299).
- Updated the locked Material for MkDocs dependency to 9.7.7, which fixes the
  DOM-based search-suggestion XSS tracked as CVE-2026-73295.

### Fixed

- Preserve the v2.3 family registry API, CLI selectors, serialized views, and
  unambiguous aliases; expose slot operations through `SlotRegistryService`
  with an explicit v2 state contract and fail-closed compatibility adapter.
- Pin Swift tokenization to the validated 0.1.24 release so clean package
  resolution cannot select an incompatible MLX dependency graph.
- Add SDK-only readiness evidence for unchanged model artifacts and pointer
  targets while retaining signed model gates for model releases.
- Validate ONNX label metadata before importing optional runtimes; malformed
  labels now fail at the metadata boundary.
- Keep local privacy-proxy request mappings scoped to one request and reject
  unknown, duplicate, or malformed placeholders on inbound restoration.
- Refresh Debian certificate and OpenSSL package pins used by the container
  build and validate release artifact size budgets against measured growth.

- Fixed verified artifact deletion and rollback on Windows Python 3.12 by
  comparing explicit creation timestamps across pathname and descriptor stat
  results, while retaining identity and in-read mutation checks.

## [2.3.0] - 2026-09-04

OpenMed 2.3 expands the stable v2 contract across privacy-safe agent and trace
workflows, multimodal asset intake, clinical evidence, local training,
cross-platform runtimes, deployment adapters, and release hardening. The final
audited `v2.2.0..v2.3.0` release-branch range contains 252 commits and 651 changed
files.

The static public Python surface grows from 37,735 to 41,729 symbols with
3,994 additions, zero removals or narrowed signatures, and zero new
deprecations. Python, Swift, Kotlin/Android, JavaScript, REST, CLI,
configuration, serialized evidence, and deployment contracts are reviewed in
the [2.2-to-2.3 migration guide](docs/migration/2.2-to-2.3.md).

### Added

- Added a dependency-free, versioned multimodal asset manifest with strict
  media and digest validation, bounded metadata-only fields, deterministic
  JSON serialization, and value-free rejection of paths, URLs, free text, and
  unknown fields (#2954).
- Added bounded streaming SHA-256 asset digests with caller-owned stream
  position restoration and value-free limit and read failures (#2979).
- Added bounded, dependency-free detection for PDF, PNG, JPEG, TIFF, DICOM,
  and WAV prefixes, with stable match, mismatch, and unknown validation results
  that do not log source bytes or trust filename extensions (#2955).
- Added strict, deterministic multimodal abstention records with typed pipeline
  stages, stable reason codes, metadata-only JSON, and value-free validation
  failures (#2977).
- Added image, PDF, DICOM, and audio profiles that validate canonical manifest
  metadata into deterministic field-and-reason findings without opening or
  decoding an asset (#2978).
- Added a closed, JSON-safe agent outcome vocabulary with success, abstention,
  reviewer-handoff, policy-denial, and failure classes, deterministic
  serialization, and value-free rejection of unknown codes or free-text
  reasons (#2950).
- Added bounded, deterministic agent-run summaries for closed outcomes,
  workflow identifiers, tool-call counts, durations, and artifact digests,
  with direct-construction invariants and value-free privacy failures (#2951).
- Added deterministic monotonic timing metadata records for agent runs and
  actions with exact integer durations and value-free validation failures
  (#2974).
- Added deterministic clinical evidence tables with source offsets, controlled
  assertion and review metadata, optional protected-value hashes, and
  value-free JSON and Markdown rendering (#2567).
- Added immutable, non-throwing consent receipt verification results with stable
  content-free outcome codes while preserving one-time receipt consumption.

- Added an audited teacher-ensemble registry for weak labeling with
  manifest-resolved PII and Privacy Filter members, bounded weights and
  agreement thresholds, checksum-validator policies, and fail-closed runtime
  source matching (#284).
- Added an experiencer-aware patient-record span filter
  (`openmed.clinical.filter_patient_record`) that partitions per-span
  `ClinicalAssertion` records into patient-record eligible and excluded sets.
  Non-patient experiencers (`family` and `other`) and hypothetical spans are
  excluded with auditable reasons; negated patient spans are retained and
  marked `refuted`. Includes a medical-device-style advisory disclaimer that
  the filter is a record-construction aid, not a clinical decision (#2251).
- Added a deterministic Jupyter notebook cell redaction helper that preserves
  code sources and execution structure, applies explicit markdown and output
  policies, removes unredacted binary MIME data, and emits counts-only,
  value-free summaries and failures (#2561).
- Added a license-quarantined MedCAT/CogStack subprocess bridge
  (`openmed/interop/bridges/medcat.py`) that shells out to a user-provided
  MedCAT process and maps its `{cui, name, score}` concept output onto
  OpenMed span-code fields (`{system, code, score}`). MedCAT is Elastic
  License 2.0 and is never imported in-process or bundled; invocation is
  blocked until the caller acknowledges the license via
  `OPENMED_ACCEPT_MEDCAT_LICENSE` or an interactive prompt. Added an empty
  `interop-gpl` extra documenting that it installs nothing (#1789).
- Added a deterministic offline resource-path portability audit with bounded
  inputs; traversal, root, reserved-name, normalization, and case-fold checks;
  immutable hash-only reports; and value-free failures (#2637).
- Added a bounded, metadata-only archive extraction safety policy with
  cross-platform traversal and link rejection, normalized duplicate detection,
  expansion limits, and immutable counts-only decisions (#2635).
- Added a deterministic export filename policy derived from validated artifact
  metadata, schema versions, and short provenance fingerprints, with path,
  raw-identifier, clock-derived, and value-leaking input rejection (#2584).
- Added a deterministic offline artifact inventory with bounded safe-path
  handling, byte counts, media types, SHA-256 fingerprints, and aggregate-only
  JSON and Markdown reports (#2581).
- Added a canonical CLI result envelope with bounded counters, artifact
  fingerprints, and remediation codes; strict JSON parsing; immutable state;
  and free-text-free failures (#2636).
- Added a deterministic CLI help-surface drift checker with canonical command,
  option, argument, and default snapshots plus machine-readable compatibility
  reports (#2583).
- Added a deterministic structured-schema snapshot compatibility checker with
  versioned field-path, type, and optionality rules plus value-free change
  evidence and canonical JSON output (#2582).
- Added fail-fast JSON Schema validation for `OpenMedConfig`, TOML files, and
  custom profiles, with aggregated value-free diagnostics, an installed schema
  path helper, and complete remote-backend field coverage (#2264).
- Added a dependency-free OpenSearch ingest redaction processor with validated
  local policies, explicitly selected fields, immutable document copies,
  cache-only defaults, and aggregate value-free diagnostics (#2389).
- Added a dependency-free Elasticsearch ingest redaction processor with
  explicit static field rules, deterministic pipeline serialization, injected
  local redaction, and counts-only value-free diagnostics (#2388).
- Added device-specific TensorRT engine export for ONNX token classifiers with
  bounded dynamic shape profiles, FP16 and fail-closed INT8 calibration,
  per-family G4 recall evidence, finite synthetic parity checks, rollback-safe
  engine and metadata publication, trusted-engine logits inference, and
  device-tier benchmark records (#834).
- Added configurable Android QNN and NNAPI execution-provider selection with
  deterministic CPU fallback, per-family operator-coverage reporting, and
  bounded PHI-free latency, span-parity, and recall evidence (#851).
- Added a dependency-optional Apache Beam redaction transform with explicit
  schema metadata, bounded record and byte state, capped retries, deterministic
  serialization, cache-only defaults, and aggregate value-free reports
  (#2387).
- Added a dependency-optional Spark redaction transform with immutable,
  pickle-safe configuration, partition-local workers, deterministic retry
  behavior, bounded serialization, and stable value-free failures (#2386).
- Added a locked Pixi Python 3.12 workflow for Linux x86_64, Intel macOS, and
  Apple Silicon macOS, with environments mirroring the development,
  documentation, Hugging Face, service, and MLX extras (#2348).
- Added parser-derived Bash, Zsh, and Fish completion scripts and documented
  the stable machine-readable CLI output workflow (#2347).
- Added a sender-authorized Electron de-identification bridge with bounded IPC,
  a shared serialized utility-process model cache, Node- and Electron-stack
  offline enforcement, renderer-safe span projection, and timeout-safe worker
  recovery (#824).
- Added a cross-browser Manifest V3 PHI guard that detects and masks text
  locally, fails closed on unscanned form submissions, persists per-site policy
  controls without raw text, and verifies zero detection-time network egress
  with a synthetic unpacked-extension test (#820).
- Added a dependency-free local capability probe for injected optional
  integrations, with deterministic availability counts, provider fingerprints,
  safe missing-extra classification, and exception-text-free JSON reports
  (#2585).
- Added a deterministic integration capability matrix covering supported
  adapters, optional requirements, policy boundaries, documentation, and
  offline test evidence, with local source and dependency validation (#2390).
- Added a deterministic offline file-sharding planner that balances declared
  local file metadata under byte and file-count limits, fingerprints normalized
  paths, rejects duplicates, and emits counts-only plans without reading files
  (#2639).
- Added crash-safe transactional trace redaction with a value-free recovery
  journal, fingerprint-verified bounded resume and rollback, transaction-owned
  staging cleanup, and idempotent completed recovery (#2559).
- Added a deterministic cost-versus-cloud benchmark with measured local
  throughput amortization, cited dated AWS and Azure paid-price tiers,
  breakeven math, JSON/Markdown CLI output, and fail-closed citation checks
  (#2342).
- Added lazy runtime wiring for validated anonymizer-provider plugins and the
  `openmed.providers` registrar compatibility group, with canonical-label and
  locale routing, deterministic Faker access, idempotent discovery, PHI-safe
  failure warnings, and built-in-generator fallback (#2341).
- Added lazy async wrappers for PII extraction, de-identification, and text
  analysis, plus ordered batch execution with an optional hard concurrency
  bound that keeps synchronous work off the event-loop thread (#2338).
- Added a Kubernetes HPA reference for aggregate queue-depth and in-flight
  request metrics, with a concurrent CPU signal, exact load-to-replica
  guidance, Prometheus Adapter wiring, bounded queue labels, and PHI-safe
  metric tests (#831).
- Added `openmed redact-files` for local-only text and line-delimited file
  redaction with atomic output, PHI-free JSON summaries, consistent surrogate
  replacement, and no source overwrite (#2278).
- Added reusable iOS Share and Action extension modules for bounded plain-text
  redaction with bundled policy selection, local-only Nano Core ML assets,
  fail-closed tokenizer loading, guaranteed runtime-cache cleanup, and
  host-returnable output that preserves original span offsets (#835).
- Added a bounded offline JSON-lines de-identification sidecar with a typed
  Tauri host and frontend bridge, model pinning, serialized process reuse,
  renderer-safe errors, strict response validation, and synthetic termination
  and egress coverage (#823).
- Added a local Q4_K_M GGUF grounding runtime with private stdin prompt
  transport, subprocess-only llama.cpp integration, deterministic top-k recall
  certification, artifact-bound SHA-256 evidence, and fail-closed loading
  (#904).
- Added a bounded, dependency-free browser network-egress proof harness with
  exact or path-scoped model-asset allowlists, immediate raw-URL disposal,
  source-safe digest reports, and fail-closed local trace validation (#2374).
- Added a deterministic offline installation smoke check with a clean
  temporary home, selected-environment entry-point and package-version proof,
  bundled-manifest validation, repeatable synthetic redaction hashes, and
  value-free failure reports (#2378).
- Added a bounded zero-upload browser privacy playground with deterministic
  local rules, trusted same-origin adapter support, aggregate-only status,
  source-safe labels, and explicit network-boundary controls (#2373).
- Added a canonical, lockfile-backed uv contributor workflow with an explicitly
  pinned CI frontend, frozen optional-extra installs, uv-native package builds,
  and documented pip and Nix fallback paths (#2339).
- Added deterministic counts-only comparator reports with fixed metric
  definitions, bounded aggregate failure accounting, hashed custom identifiers,
  immutable sanitized state, environment fingerprints, and value-free JSON,
  Markdown, and write errors (#2380).
- Added a standard-library Agent Skills exporter for deterministic ZIP and
  tar.gz bundles with per-file SHA-256 manifests, source revision provenance,
  data-driven host and topical-pack selection, portable source-path checks,
  and rollback-safe overwrite handling (#2307).
- Added a deterministic offline Agent Skills validation gate for frontmatter,
  identifiers, local references, pack membership, and executable-helper help
  and test contracts, with symlink and local-path containment, path-only
  diagnostics, scratch-isolated helper probes, and a dedicated CI workflow
  that runs every focused skill test (#2306).
- Added the local-first `setup-openmed` skill and versioned de-identification
  policy template for collecting five bounded privacy decisions, producing a
  deterministic atomically written review draft with path-free status output,
  and stopping at an explicit human approval gate before the policy can control
  a run (#2305).
- Added an offline-first self-hosted Compose bundle with loopback-only default
  publishing, a hardened non-root runtime, persistent cache and read-only model
  mounts, an internal network, bounded logs and processes, a readiness probe,
  and opt-in-only remote integrations (#2372).
- Added a local-only self-hosted redaction service with explicit text and UTF-8
  file workflows, deterministic offline defaults, counts-only review state,
  loopback Host and request-size guards, content-free errors, and an accessible
  aggregate-status page (#2371).
- Added a deterministic synthetic-only de-identification comparator harness
  with explicit fail-closed fixture provenance, enforced offline execution,
  bounded inputs, aggregate privacy metrics, resource budgets, and source-safe
  reports (#2379).
- Added an opt-in bundled-model manifest and offline bootstrap for the small
  English PII model, with registry checksum and license pins, mandatory cached
  artifact-integrity proof, concurrency-safe socket guarding, and no silent
  network fallback (#2375).
- Added deterministic offline bootstrap diagnostics for cache readiness,
  integrity manifests, optional dependencies, and local-only configuration,
  with stable exit codes and value-free human and JSON reports (#2376).
- Added a deterministic standalone local-redactor manifest with a synchronized
  package/dependency boundary, permissive-license enforcement, explicit opt-in
  integrations, and excluded restricted dependencies and assets (#2377).
- Added metadata-only local agent trace-store discovery with platform-aware
  defaults, explicit opt-out, no content reads or symlink following, PHI-free
  store labels, and aggregate counts and byte sizes (#2279).
- Added deterministic spawn-backed parallel trace-file sharding with fresh
  per-file stores, stable input-order merging, safe sequential fallback, and
  PHI-minimized aggregate failure metadata (#2285).
- Added a local registry for training-conversation schemas with collision-safe
  aliases, recursive format detection, fail-closed validation, and hashed
  value-free diagnostics (#2286).
- Added a role-message training schema adapter with recursive content-path
  redaction, deterministic structure preservation, hashed path diagnostics, and
  fail-closed handling for cycles and unknown parts (#2287).
- Added a preference-pair training schema adapter with structure-preserving
  redaction, bounded span reconciliation, validated schema-version reports, and
  privacy-safe labels and diagnostics (#2288).
- Added a local-first, schema-preserving columnar trace-batch adapter with
  bounded iteration, nested text-path redaction, deterministic defaults,
  unchanged labels and metadata, and hashed value-free diagnostics (#2289).
- Added a streaming, schema-preserving JSONL agent-trace content walker and
  rewriter with explicit string paths, value-free errors, duplicate-key
  rejection, same-file overwrite protection, and caller-supplied local
  transforms (#2280).
- Added structure-aware tool-call trace redaction for JSON objects and encoded
  payloads, with caller-controlled content paths, deterministic serialization,
  hashed path-only reports, and a local-only default de-identifier (#2281).
- Added local credential and secret-token detection for authorization headers,
  environment values, provider tokens, and private keys, with bounded scanning
  and value-free, hashed diagnostics (#2283).
- Added bounded-memory streaming redaction for structured trace records and
  NDJSON, with independent record and byte limits, deterministic pseudonyms,
  aggregate-only progress, and local cancellation (#2284).
- Added a deterministic, read-only local trace privacy inventory with
  counts-only store, category, and file aggregates; byte ranges; file-status
  totals; hashed caller-supplied labels; and value-free renderers (#2290).
- Added local-only transactional in-place trace redaction with sibling
  temporary files, source-consistency checks, exclusive backups, metadata
  preservation, atomic replacement, cleanup, and value-free errors (#2291).
- Added a deterministic offline trace-fidelity verifier that limits changes to
  declared content fields; preserves order, linkage, identifiers, timestamps,
  labels, scalar types, and structure; and emits hashed value-free diagnostics
  (#2292).
- Added versioned topical agent-skill packs for privacy, interoperability,
  coding, evaluation, and research, with an offline deterministic builder,
  membership and size-budget validation, canonical relative links,
  selection-only output, and fail-closed output preflight (#2303).
- Added the deterministic `ask-openmed` workflow router skill, with a
  fail-closed privacy override for ambiguous or negated safety statements,
  fixed intake-to-verification handoff ordering, canonical links to existing
  skills, and PHI-free route diagnostics (#2304).
- Added standard-library HTML/HTM visible-text extraction with source character
  offsets and markup-preserving redaction write-back (#278).
- Added an offline, versioned key-lifecycle helper and operator guide for
  audit-key rotation, retired-key verification, surrogate-vault re-keying,
  environment isolation, and file-permission hygiene without serializing keys.
- Added conservative two- and three-column PDF reading-order reconstruction,
  preserving source word bboxes and character-span projection while leaving
  single-column extraction byte-for-byte compatible with the source-order path.
- Added deterministic, local redacted-PDF rendering with burned-in opaque
  rectangles, clean non-PHI text-layer reconstruction, global source-text
  removal verification, masked page-layout fidelity reports, synthetic fixtures,
  enforceable regression gates, bounded raster budgets, Type 3 font rejection,
  and plaintext-free serialized evidence with sanitized render errors.
- Added a rooted, backward-compatible public error taxonomy with stable
  machine-readable codes, actionable PHI-safe diagnostics, REST/MCP mappings,
  synthetic contract fixtures, and API documentation.
- Added a production browser token-classification runtime with typed batched
  WebGPU inference, deterministic local WASM fallback, an audited WGSL
  classification head, Python-reference parity and recall gates, per-device
  warm/cold benchmark records, and real headless-browser coverage.
- Added local EML header, plain-text, HTML, and attachment PHI redaction with
  decoded source-offset maps, deterministic safety sweeps, image-only PDF
  attachment output, and an explicit isolated `extract-msg` bridge extra for
  optional Outlook MSG input.
- Added committed Android OpenMedKit release-AAR and offline cold-start budgets,
  with blocking Gradle/CI gates and measured values in the Android job summary.
- Added a Triton ONNX model-repository generator and configuration-selected
  KServe V2 HTTP/gRPC inference backend with local tokenization and decoding,
  mocked local/remote span-parity coverage, and no bundled serving runtime.
- Added a Kopf-based Kubernetes model operator with the namespaced
  `OpenMedModel` CRD, manifest-pointer warm-pool rollouts, lifecycle conditions
  and Events, retained-version rollback, least-privilege RBAC, hardened
  deployment assets, operator documentation, and a synthetic fake-API reconcile
  suite.
- Added a BigQuery-compatible warehouse remote-function handler that validates
  batched row envelopes, groups policy-specific calls through `process_batch`,
  emits PHI-safe error replies, and ships synthetic tests, container deployment
  guidance, and registration DDL (#839).
- Added a deterministic, fully offline `openmed init` project scaffold with
  researcher, app-developer, and data-engineer presets, bundled OpenMedConfig
  schema validation, synthetic starter pipelines, and collision-safe reruns.
- Added opt-in, no-PHI OpenTelemetry spans and aggregate histograms for all ten
  core privacy-pipeline stages, with lazy optional imports, no exporter by
  default, shared `Timer` measurements, synthetic leakage regression tests, and
  an `otel` installation extra.
- Added a minimal local-artifact `edge-sbc` ONNX Runtime profile, native ARM64
  Raspberry Pi and Jetson synthetic benchmark workflow, aggregate cold-start,
  token-throughput, install-size, and peak-RSS records, plus fail-closed
  footprint budgets and archived ARM64 proxy evidence.

### Changed

- Removed the scheduled and manual GitHub-hosted model conversion and Hugging
  Face publication workflows, removed the daily model release-gate cron, and
  removed the hosted Apple Silicon model-conversion smoke job. Model conversion,
  evaluation, and publication remain explicit local maintainer operations
  (#2961).
- Optimized MLX Privacy Filter decoding with bounded BIOES transition-table
  reuse, equivalent NumPy and pure-Python paths, span-local grapheme work,
  binary32-compatible confidence reconstruction, and opt-in kernel compilation
  controls (#2946).

### Fixed

- The `openmed` npm package now defaults to the public
  `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-onnx-android` repository
  (exported as `DEFAULT_MODEL_ID`) and routes `-onnx-android` model ids through
  `loadOnnxModel()` instead of the unavailable former default.
- The `openmed` npm package aligns Transformers.js token-classification output
  back to the source text before BIO decoding through `alignTokenOffsets()`;
  `extractPii()` requests `ignore_labels: []` to retain the full sequence. The
  documented `loadOnnxModel()` to `deidentify()` path no longer silently returns
  zero spans solely because the runtime omits character offsets.
- Token alignment preserves decomposed accents and supplementary Unicode
  letters. Unalignable tokens fail with a content-free error instead of
  silently producing incomplete redaction; custom pipelines can supply exact
  source offsets.

- Preserved the v2.2 numeric-offset TypeScript contracts while adding raw-token
  input types. Model loaders align output and retain runtime metadata and
  resource disposal; the browser extension remains source-compatible.
- Removed obsolete Debian vulnerability exceptions after the current image
  report confirmed they no longer apply; security thresholds are unchanged.

### Known dependency limitation

- Optional agent, LlamaIndex, QuickUMLS, and scrubadub dependency trees include
  NLTK 3.10.3, affected by model-artifact path-security advisory
  [CVE-2026-81726](https://github.com/nltk/nltk/security/advisories/GHSA-8mgp-746c-j5xp).
  No fixed release is published as of 2026-09-04. OpenMed does not call the
  affected APIs, and its service image does not install NLTK. Do not expose
  NLTK model import/export paths to untrusted input in optional integrations.
  The CI waiver is scoped to this CVE, the `nltk` package, and `uv.lock`, and
  expires on 2026-09-11; it cannot suppress a fixed upstream release.

## [2.2.0] - 2026-08-21

OpenMed 2.2 completes the trustworthy clinical-data-exchange milestone across
terminology grounding, document intake, FHIR, OMOP, structured privacy, MCP,
service security, local model runtimes, and offline release evidence. The final
audited `v2.1.0..v2.2.0` range contains 111 commits and 571 changed files.
GitHub generated notes associate 38 PRs with that range, including the
contributor commits preserved by maintainer integration batches.

The static public Python surface grows from 31,619 to 37,735 symbols with
6,116 additions, zero removals or narrowed signatures, and zero new
deprecations. The REST surface grows additively from 17 to 19 paths and from
15 to 17 component schemas through `POST /ground` and
`POST /pii/deidentify/stream`. Swift adds public Maple and Compass local-model
runtimes without removing an existing package API. Android keeps its public
method signatures while making diagnostic descriptions and internal logging
PHI-safe by default.

### Added

- Added pinned DeepGrove Maple Preview support through Python MLX-LM and a
  native OpenMedKit MLX architecture, with privacy-bounded PII removal,
  clinical entities, directed relations, and note-grounded reasoning/chat.
  Added polished iOS scanning, Android Compose, and browser WebGPU demos plus
  reproducible 4-bit/8-bit MLX planning and checksum-verified ONNX/ORT bundle
  tooling. Model weights remain external and every clinical or disclosure
  result requires human review.
- Added first-class Cohere Compass vision-language inference for the five
  OpenMed North Micro Vision MLX precision variants: a native Python runtime,
  a shared OpenMedKit Swift/iOS runtime, local and Hub artifact loading,
  native-resolution image processing, and deterministic text/image parity
  tests across Python and Swift.
- Added a four-part, synthetic-only Jupyter notebook gallery for redaction,
  batch processing, FHIR export, and multilingual evaluation, with offline
  execution and committed-output freshness checks in CI.
- Added a local-first terminology workbench with checksum-pinned vocabulary
  snapshots, exact and ranked grounding, calibration, section context,
  caller-supplied Athena and crosswalk support, value-free provenance, and
  explicit terminology-conflict decisions.
- Added FHIR R4 patient-summary and clinical-document assembly, explicit R4/R5
  conversion boundaries, local profile validation, Bundle reference-integrity
  reports, privacy-safe SDC form handling, OperationOutcome helpers, Bulk Data
  pagination and resumable digest-only checkpoints, and a FHIR-to-OMOP CDM 5.4
  bridge with caller-supplied vocabulary mappings.
- Added deterministic clinical form and key/value extraction, cross-format
  offset projection, PDF table reconstruction, XLSX/PPTX/ODT intake, HL7 v2
  narrative handling, X12 837 redaction, and fail-closed MIME quarantine for
  document intake.
- Added structured privacy profiling and release controls for k-anonymity,
  l-diversity, t-closeness, membership-inference self-tests, aggregate-only
  differential privacy, qualified-review evidence, and local ARX/sdcMicro
  bridge boundaries.
- Added PHI-safe integrations for Arrow Flight, SQLAlchemy, PostgreSQL
  PL/Python, executable UDFs, distributed SQL, Dataflow, Dagster, Ray,
  pandas-on-Spark, search ingest, and stream processors.
- Added service grounding and streaming de-identification routes, GraphQL,
  backpressure and batching controls, load-test assets, model-cache quotas,
  a CPU INT8 token-classification path, and additive Go/TypeScript client
  coverage.
- Added mTLS, HMAC replay protection, prompt-injection guards, MCP protected
  resource and OAuth-style authorization boundaries, consent receipts,
  upstream endpoint policy, and Part 11-oriented aggregate audit evidence.
- Added local-first Android inference guards with no INTERNET permission,
  socket-denial tests, opt-in typed aggregate logging, hashed entity
  descriptions, and explicit assistive-use documentation.
- Added hard-negative mining, per-language identifier/date traps, clinical
  domain coverage, FHIR round-trip fixtures, timeline provenance, and the
  versioned v2.2 synthetic conformance matrix with pinned FHIR, OMOP, and
  evidence hashes.
- Added optional `fhir`, `dagster`, and `sqlalchemy` extras, expanded the
  multimodal and service extras, and added the `openmed-executable-udf` entry
  point.

### Changed

- Grounding, interoperability, structured privacy, service, and MCP features
  remain offline-first and require caller-supplied licensed terminology,
  credentials, models, or external runtimes where applicable; no restricted
  vocabulary or real-patient fixture is bundled.
- Android `EntityPrediction.description` now emits label, offsets,
  confidence, and a SHA-256 digest instead of raw detected text. Applications
  that need a local UI preview must read the explicit `text` field and must not
  send it to diagnostics or telemetry.
- Active Python, npm, Swift, Android/JitPack, Helm, container, website, and
  documentation coordinates now target `2.2.0` / `v2.2.0`.
- The final candidate wheel is reproducibly 4,134,629 bytes and remains within
  the committed 4,483,996-byte maximum. The gate retains its 4,076,360-byte
  baseline and 10% headroom; the payload contains source, synthetic metadata,
  and the committed model manifest rather than an unexpected binary or
  restricted vocabulary asset.

### Fixed

- Fixed production builds to emit Core Metadata 2.4 for compatibility with the
  PyPI publisher, pinned the recovery workflow for older immutable tags, and
  made npm recovery skip an existing version only after its source commit and
  packaged contents match a fresh tag build.
- Stopped redundant tag-triggered Pages deployments that GitHub's master-only
  environment protection rules reject; documentation continues to deploy from
  `master`.
- Restored the v2.1 public `openmed.clinical.grounding.SnapshotManifest`
  binding while exposing the new vocabulary manifest as
  `VocabularySnapshotManifest`, and retained `ConceptResolver` as a public
  type alias after the OMOP exporter became a package. The v2.1-to-v2.2 static
  API gate now reports zero breaking symbols.
- Reconciled the combined v2.2 batches so FHIR profiles, OMOP mappings,
  grounding provenance, privacy reports, service schemas, generated clients,
  documentation publication, and shared fixtures agree on one integrated
  contract.

### Release integration ledger

- GitHub-generated release-note PRs (38): #2228, #2230, #2237, #2239, #2241,
  #2243, #2244, #2245, #2541, #2543, #2548, #2549, #2550, #2551, #2678,
  #2679, #2680, #2681, #2682, #2685, #2686, #2687, #2688, #2689, #2690,
  #2691, #2692, #2693, #2694, #2695, #2696, #2698, #2699, #2700, #2885,
  #2886, #2887, and #2891.
- The GitHub generated-note set is intentionally smaller than the complete
  111-commit ancestry range because the maintainer batches preserve source
  contributor commits while presenting one reviewed integration PR per
  coherent subsystem.

## [2.1.0] - 2026-08-12

OpenMed 2.1 is the first feature release on the stable v2 line. The audited
source scope covers every current-master change after the `v2.0.0` integration
boundary at `b9ab7a3d`. The current published `v2.0.0` tag resolves to the
rewritten-history commit `94ace7d` and is an ancestor of `master` through that
boundary. Public API compatibility compares the tagged trees directly, while
the integration ledger below follows changes after the integration boundary.

The range adds clinical section, note-type, relation, temporal, coreference,
radiology, discharge, medication, dosing, and fact-faithfulness workflows;
offline terminology grounding, OMOP, FHIR, OpenEHR, cohort, and clinical MCP
surfaces; structured generalization, relational privacy, differential-privacy,
streaming, and attacker-model risk tools; multilingual, RTF, DICOM-SR, OCR,
Android, Flutter, Beam, Ray, Spark, plugin, and model-cache adapters; and
expanded deterministic, signed, rollback-safe evaluation and release gates.

The static Python API grows from 20,538 to 31,619 public symbols with 11,081
additions, zero breaking changes, and zero new deprecations. REST grows
additively from 15 paths and 12 component schemas to 17 paths and 15 schemas.
Android's offset implementation now matches the documented Unicode scalar
contract; callers that treated offsets as Kotlin UTF-16 indices for non-BMP
text should follow `docs/migration/2.0-to-2.1.md`.

### Added

- Added dependency-free OpenDocument Text (`.odt`) extraction with paragraph
  and list reading order, deterministic table linearization, character-offset
  source maps, multimodal registry discovery, and usage documentation (#857).
- Added a read-only Strawberry GraphQL endpoint for selective analysis and
  de-identification fields, canonical entity discovery, policy details, safe
  aggregate risk facets, introspection, and deterministic SDL export (#828).
- Added versioned HMAC-SHA256 request signing over method, path, timestamp,
  nonce, and body digest, with client-side header helpers, bounded fail-closed
  replay protection, and verifier-compatible signatures on async job webhooks
  (#849).
- Added a weekday-themed model release orchestrator that chains conversion,
  synthetic evaluation, signed release gates, model-card generation,
  publication, fresh-environment smoke checks, last-green rollback, quarantine
  reporting, and an append-only offline audit ledger (#1243).
- Completed longitudinal document linking with exact caller-supplied patient
  boundaries, conservative cross-document entity de-duplication with complete
  hashed occurrence provenance, and summary-card/timeline adapters (#1284).
- Added offline family-transfer adapter routing that prefers installed target
  adapters, falls back to compatible donor adapters with scored provenance,
  and returns explicit unsupported or unavailable routing failures (#1331).
- Added stdlib-only RTF text extraction (`openmed.multimodal.extract_rtf`,
  dispatched by `redact_document` for `.rtf`) with a character-offset map back
  to the source. Destination groups such as `\fonttbl`, `\colortbl`, `\info`,
  `\pict`, and `\*`-marked extensions are skipped; control words, control
  symbols, `\'hh` codepage escapes (`\ansicpg`-aware), `\uN` Unicode escapes
  with the group-scoped `\ucN` fallback count, and `\bin` payloads are handled
  without leaking markup into the extracted text (#856).
- Completed clinical temporal timeline composition with DCT/TIMEX anchors on
  every ordered event, transitively reduced public TLINK graphs, metric-ready
  edge keys, and retained/pruned privacy-safe decision provenance (#1253).
- Added closure-aware temporal TLINK F1, PHI-safe transitive-closure
  consistency scoring, a zero-violation blocking gate, and synthetic
  discharge-summary gold with DCT, EVENT-TIMEX, EVENT-EVENT, reduction, and
  contradiction-trap coverage (#1309).
- Added deterministic OncoTree tumor-type mapping
  (`openmed.clinical.load_oncotree`, `map_tumor_type`) against a
  caller-supplied local release snapshot (path / `OPENMED_ONCOTREE_PATH` and
  version / `OPENMED_ONCOTREE_VERSION`; nothing is bundled or downloaded). The
  snapshot must be a flat JSON list of tumor-type nodes; nested OncoTree tree
  dumps are unsupported. Exact and normalized name/code lookup supports an
  optional caller-supplied `synonyms` list and indexes history and revocation
  aliases with current codes winning collisions; unmatched or ambiguous
  mentions stay unmapped with a reason (no fuzzy/lexical fallback).
  Results are version-stamped `OncoTreeMapping` values. Includes synthetic
  golden fixtures and `oncotree_top1_accuracy` evaluation support.
- Added an experimental `yasbd` sentence-segmentation backend selectable via
  `segment_text(..., backend="yasbd")` and
  `analyze_text(..., sentence_backend="yasbd")`, backed by the optional
  `yasbd-lib` extra. The default routing and core dependency set remain
  unchanged; opt-in spans are normalized to OpenMed's exact contiguous-offset
  contract, with explicit errors for missing dependencies, unknown backends,
  and conflicting preconstructed segmenters (#1848).
- Added deterministic Urdu-versus-Arabic disambiguation for shared Arabic
  script runs. `urdu_language_evidence()` scores the six Urdu-exclusive letters
  (tteh, ddal, rreh, noon ghunna, heh doachashmee, yeh barree) and their sixteen
  Arabic presentation forms, derived from single-character NFKC decompositions
  so the Koranic stop-sign ligatures `U+FDF0`/`U+FDF1` are excluded. Extended
  Arabic-Indic digits reinforce an existing letter signal but never trigger one,
  keeping Persian on the Arabic route. Evidence moves `ur` ahead of `ar` in the
  run's candidate order, and runs report `stdlib:urdu-cues` when an Urdu pack is
  registered or `stdlib:arabic-fallback` at a lower confidence when none is.
  Script-run offsets and grapheme boundaries are unchanged (#1571).

- Registered the Indic and Urdu routing candidates (`mr`, `ne`, `bn`, `as`,
  `ta`, `kn`, `ml`, `gu`, `pa`, `or`, `ur`) across the public language
  surfaces. Nepali and Urdu now have display names, model prefixes, and REST,
  MCP, TypeScript, and Go language enums; Nepali resolves to Faker's native
  `ne_NP` locale. Languages in `USER_SUPPLIED_MODEL_LANGUAGES` claim no bundled
  default model and raise an actionable `ValueError` naming every user-supplied
  code when `model_name` is omitted, while `SUPPORTED_LANGUAGES` stays
  model-backed-only so documented model-backed counts are unchanged (#1569).
- Promoted Vietnamese (`vi`) to a model-backed PII language pack routed to
  `OpenMed/OpenMed-PII-Vietnamese-SuperClinical-Small-44M-v1`, taking
  `SUPPORTED_LANGUAGES` to 35 codes. Adds Vietnamese month names, deterministic
  locale PHI generation, `vi_VN` surrogate and CCCD provider coverage across the
  REST, MCP, TypeScript, and Go surfaces, and a second synthetic golden i18n
  fixture exercising a native `ngày D tháng M năm YYYY` date, an `0xx` mobile,
  a 12-digit CCCD, and a diacritic-bearing address (#263).

- Added grapheme-aligned mixed-script run routing. `segment_by_script` now
  yields `ScriptRun`, a tuple-compatible `NamedTuple`, and every run boundary
  falls on an extended grapheme-cluster boundary, so a run can no longer split a
  combining sequence, an Indic virama conjunct, a zero-width joiner sequence, or
  a regional-indicator pair. Each cluster takes the script of its first
  script-bearing code point, keeping a cross-script combining mark attached to
  the base character it decorates. `LanguageRun` gained `candidates`,
  `normalizer`, `tokenizer`, and `numeral_set`, and `SCRIPT_NORMALIZERS`,
  `SCRIPT_NUMERAL_SETS`, `normalizer_for_script`, and `numeral_set_for_script`
  expose the per-script routing tables (#1570).

- Added `decide_rollback()` in `openmed/eval/rollout.py`, the pure decision
  function mapping a gate diff to a rollback target. It diffs monitored
  per-label recall and residual leakage against the committed last-green
  baseline via `eval/history.diff_against_baseline`, applies the shared
  `G7_RECALL_DROP_LIMIT` tolerance, and returns `HOLD` / `ADVANCE` /
  `ROLLBACK`. A regression past tolerance rolls back to the committed
  `last_green` pointer and never advances, even when the candidate's own gate
  is `RELEASABLE`. The decision is side-effect-free and reproducible from the
  report plus committed baseline and rollout state with no live API call, and
  emits a PHI-free audit record carrying metric names, numeric deltas, store
  keys and hashes only (#1803).
- Added a read-only catalog coherence gate that checks every `models.jsonl`
  `canonical_labels` value against `openmed.core.labels.CANONICAL_LABELS`,
  resolving aliases (`CHEM`/`SIMPLE_CHEMICAL` -> `CHEMICAL`) while still
  rejecting labels that only survive `normalize_label`'s `OTHER` fallthrough;
  exposed as `openmed.core.labels.is_recognized_label`,
  `openmed.core.catalog_coherence.manifest_label_errors`, and a `Catalog
  coherence` workflow (#2246).

### Changed

- Script runs that previously began inside a grapheme cluster now begin at the
  cluster boundary. A token opening with a combining mark, such as the Gurmukhi
  addak U+0A71, starts one code point earlier because UAX #29 binds that mark to
  the preceding separator. Offsets remain half-open code-point indices and every
  run still tiles the source exactly (#1570).
### Fixed

- Separated fail-closed model promotion from tag-driven Library/SDK
  publication so an SDK tag cannot accidentally attempt a pointer promotion
  without a staged challenger, while retaining API compatibility and migration
  enforcement in the tag-driven provenance job. Recalibrated the synthetic
  Chinese and Indic throughput gate from six GitHub-hosted Ubuntu runs instead
  of comparing hosted Linux against an Apple Silicon workstation baseline.
  Also fixed Transformers 5 local-snapshot loading so `local_files_only` is not
  forwarded twice to `AutoConfig`.

- Refreshed the canonical public model snapshot from 1,520 to 2,266 entries and
  restored the Android AAR's generated on-device catalog with 753 permissively
  licensed ONNX/TFLite entries. Manifest refreshes now disable implicit Hub
  authentication, preserve audited metadata for retained and converted models,
  distinguish generative PII models from token-classification evidence, and
  retain MIT license metadata. Android packaging now fails closed instead of
  writing an empty catalog.

- Replaced the Tamil default's authenticated-only checkpoint with the existing
  public multilingual placeholder and classified Tamil alongside Russian as a
  non-model-backed compatibility route. The stable
  `pii_ta_msuperclinical_large` registry key now resolves to that placeholder;
  production Tamil extraction still requires explicitly qualified weights.

- Fixed quadratic script segmentation on text containing long combining-mark
  runs whose marks carry a different script from their base. Such input passes
  `validate_pii_input` because the combining and format-sequence guards reset on
  each other's characters, and previously cost seconds per document in
  `segment_by_script`, `route_runs`, and `is_indic_text`. Cluster starts are now
  memoized so segmentation stays linear (#1570).

- Fixed `Pipeline.stage2_language_script` rejecting national-ID-only and
  user-supplied language codes that `openmed.core.pii` already accepted, so an
  explicit `lang` is no longer refused one stage earlier (#1569).
- Fixed the shared input gateway rejecting `USER_SUPPLIED_MODEL_LANGUAGES`
  codes. `openmed.utils.gateway.validate_language` now includes them in its
  default acceptance set, so the REST and MCP edges accept every code they
  advertise on their language enums instead of returning `unsupported_language`
  for `ne` and `ur`. `include_national_id` still toggles exactly
  `NATIONAL_ID_ONLY_LANGUAGES` (#1569).
- Fixed day-first date handling for Vietnamese so shifted, replacement, and
  format-preserving date surrogates all render `DD/MM/YYYY` instead of
  `MM/DD/YYYY`, matching the `dmy` locale contract already declared for `vi`
  (#263).
- Corrected the `languages` metadata on the 18 `OpenMed-PII-Vietnamese-*`
  manifest rows from `["en"]` to `["vi"]`, so Vietnamese PII checkpoints resolve
  through `get_pii_models_by_language("vi")`. Those 34 registry keys move from
  `pii_vietnamese_*` to `pii_vi_*` and, as with the Bengali, Chinese, and Tamil
  reclassification, they no longer appear in
  `get_pii_models_by_language("en")`, which drops from 219 to 185 entries
  (#263).
- Fixed the PySpark batch de-identification adapter so
  `make_deidentify_udf()` supplies concrete pandas `Series` annotations during
  UDF construction instead of failing with an unsupported `Any` signature
  (#1942).
- Fixed `openmed risk discover`, `risk assess`, and `risk anonymize` handling
  of UTF-8 BOM-prefixed CSV and TSV schemas so the first column is classified
  consistently, and added bounded validation causes to structured-release CLI
  errors instead of replacing actionable `TypeError` and `ValueError` details
  with a generic schema mismatch.

### Release integration ledger

- PR-associated integrations (213): #335, #340, #1286, #1315, #1344,
  #1358, #1360, #1369, #1370, #1903, #1904, #1905, #1906, #1907,
  #1909, #1910, #1911, #1912, #1913, #1914, #1915, #1916, #1917, #1918,
  #1919, #1920, #1921, #1922, #1923, #1924, #1925, #1926, #1928, #1929,
  #1930, #1931, #1932, #1933, #1934, #1935, #1936, #1937, #1938, #1940,
  #1941, #1943, #1945, #1946, #1949, #1951, #1953, #1954, #1955, #1956,
  #1957, #1958, #1959, #1960, #1972, #1982, #1984, #1987, #1988, #1993,
  #1994, #1996, #1997, #1999, #2000, #2001, #2002, #2003, #2004, #2005,
  #2006, #2007, #2008, #2009, #2010, #2011, #2012, #2013, #2014, #2017,
  #2018, #2019, #2021, #2022, #2023, #2024, #2025, #2026, #2041, #2043,
  #2045, #2047, #2050, #2052, #2054, #2055, #2056, #2057, #2058, #2059,
  #2060, #2061, #2062, #2063, #2064, #2065, #2066, #2067, #2068, #2070,
  #2071, #2072, #2073, #2074, #2075, #2076, #2077, #2078, #2079, #2080,
  #2081, #2084, #2086, #2087, #2088, #2089, #2090, #2091, #2103, #2104,
  #2105, #2106, #2108, #2110, #2111, #2112, #2114, #2115, #2116, #2117,
  #2118, #2119, #2120, #2121, #2122, #2124, #2125, #2126, #2128, #2129,
  #2131, #2132, #2134, #2136, #2137, #2138, #2139, #2141, #2143, #2144,
  #2145, #2146, #2147, #2148, #2150, #2151, #2153, #2180, #2182, #2183,
  #2184, #2188, #2189, #2190, #2194, #2198, #2199, #2201, #2203, #2205,
  #2207, #2209, #2211, #2212, #2213, #2216, #2217, #2218, #2219, #2221,
  #2222, #2223, #2224, #2231, #2232, #2235, #2236, #2238, #2240, #2242,
  #2253, #2256, #2266, #2269, #2270, #2271, #2272, #2273, and #2275.
- Direct integrations: `9b867bcc` (nursing-care observation domain),
  `9b3fa7b4` (TNM extraction), `3c5dad71` (HGVS parsing), `e41628df` (NER
  family label maps), `37d5817f` (release run ledger), `544e75bf` (private
  marketplace owner email), and `a6e10b6b` (README maintenance).
- Final release hardening in this change set covers public-manifest refresh,
  fail-closed Android catalog generation, lazy-export API comparison, release
  workflow defaults, dependency policy, deterministic test reliability, and
  fail-closed Pages artifact boundaries. It is described here without a
  preassigned commit hash so the permanent changelog remains correct after
  maintainer review and merge.
- GitHub's generated-note set contains 153 entries. The ancestry ledger above
  is authoritative for range accounting because it also includes integrations
  excluded from generated notes and direct commits without associated PRs.

## [2.0.0] - 2026-07-28

OpenMed 2.0 expands the local-first privacy, clinical extraction, evaluation,
and deployment stack across Python, Swift, Kotlin/Android, JavaScript, MCP, and
container environments. The release preserves the documented v1 Python entry
points and REST paths while establishing explicit multilingual, structured,
agent-tool, and release-evidence contracts for the v2 line.

### Added
- Added an offline nursing-care observation zero-shot domain with display
  label mappings (IntakeOutput, LineDrainTube, RiskScore, MobilityStatus,
  CareIntervention, PainScore, SkinAssessment), canonical policy label
  metadata, synthetic per-label fixture coverage for risk-score and
  line/drain/tube spans, and domain-coverage evaluation integration (#910).

- Expanded built-in PII routing to 34 language codes and added deterministic
  identifier, date, phone, address, and surrogate support across Chinese,
  Indic, African, Nordic, Central and Eastern European, Russian, Urdu,
  Vietnamese, and regional Arabic workflows.
- Added offset-preserving normalization and segmentation for full-width and
  half-width text, native digits, Simplified and Traditional Chinese,
  Chinese numerals and word boundaries, Indic graphemes and legacy encodings,
  cross-script transliteration, code-mixed Hinglish, and confusable text.
- Added China PIPL, India DPDP and ABDM, South Africa POPIA, Nigeria NDPA,
  Kenya DPA, Egypt PDPL, Morocco Law 09-08, pan-African Malabo, GDPR, EU AI
  Act, ISO 27701/27001, consent-tag, and data-residency evidence workflows.
- Added script-correct multilingual surrogates, Chinese address and Pinyin name
  handling, India identifier and transliterated-name consistency, African
  locale providers, and checksum-valid national-identifier replacements.
- Added deterministic SMS, low-resource CPU, air-gapped installation, model
  integrity verification, crash-safe batch resume, tamper-evident audit,
  Safe Harbor attestation, k-anonymity, adversarial-PHI, and leakage-dashboard
  paths.
- Added an offline structured-data release-risk workflow with advisory
  quasi-identifier discovery, explicit reviewer overrides, patient-level
  k-anonymity, distinct or entropy l-diversity, variational t-closeness,
  bounded hierarchy and suppression search, whole-privacy-unit suppression,
  materialized-output revalidation, and rollback-safe publication.
- Added exact offline reference-population assessment over row-level or keyed
  longitudinal profiles, with k-map, exact-linkage risk, delta-presence,
  conservative unmatched-profile handling, explicit model assumptions, and
  separate data, schema, policy, and integrity digests. Aggregate results do
  not serialize raw profiles or privacy-unit values.
- Added aggregate-only structured-risk dashboards, a strict `openmed risk gate`
  CI command, deterministic expert-review evidence, and expert-authored
  Ed25519 attestations that independently verify signature, evidence binding,
  conclusion, and freshness without claiming automated Expert Determination.
- Added radiology section and finding extraction, serial measurement trends,
  longitudinal document linking, clinical coreference, temporal normalization,
  abbreviation disambiguation, multilingual relations, flowsheets, lab panels,
  discharge summaries, procedures, pulmonology, and pediatrics coverage.
- Added local adapters and packaging for OpenMRS, DHIS2, OpenHIM, community
  health forms, WHO SMART profiles, PySpark, Prefect, scrubadub, LlamaIndex,
  scispaCy, QuickUMLS, and offline ICD-11 grounding.
- Added a typed MCP tool registry with annotations and structured output,
  an `openmed-mcp` entry point, an MCP-enabled container and Compose service,
  and portable repository skills plus agent-oriented documentation feeds.
- Added Chinese and Indic throughput gates, multilingual golden fixtures,
  annotation-agreement and corpus-quality evidence, parser fuzzing, regression
  tracking, model-size and ARM latency budgets, and a fail-closed signed
  release-readiness decision.
- Added watchOS and visionOS OpenMedKit targets, grapheme-safe Swift span
  parity, compact on-device segmenters, Android `EntityPrediction` metadata and
  `OpenMedSpan`, GGUF and WebGPU export guidance, and reproducible Nix
  development environments.
- Added deterministic, fully local longitudinal document linking with
  MinHash-based near-duplicate clustering, directional amendment edges,
  retained superseded documents, and non-text source/target provenance on
  every relationship (#1835).
- Added a PySpark `pandas_udf` adapter (`openmed.interop.spark_udf`) for
  redacting free-text Spark DataFrame columns at warehouse scale via
  `make_deidentify_udf()` and the `deidentify_columns()` convenience helper,
  with the OpenMed model loaded lazily and cached per executor worker
  process. `pyspark` is imported lazily and stays behind the existing `spark`
  extra; the adapter is registered as `spark` in `openmed.interop` (#1816).
- Added a procedures zero-shot domain for surgical and diagnostic procedures,
  devices, and surgical approach, with a new `DEVICE` canonical label,
  keyword routing metadata, and canonical label normalization (#313).
- Added deterministic serial measurement trends that group repeated entities,
  normalize compatible units, order points through the clinical timeline,
  preserve source spans and incomparable readings, and emit a clinician-review
  advisory with synthetic offline direction and grouping gates (#1831).
- Added word-aware Chinese Pinyin romanization with tone-mark, numeric-tone,
  and heteronym output, plus deterministic Han name surrogates and
  tone-insensitive Pinyin vault keys for consistent Chinese name matching.
- Added a fail-closed, signed release-readiness gate that verifies signed model
  gate evidence, release documentation, a machine-readable API compatibility
  report, the public clinical disclaimer, and workflow-produced golden-suite
  evidence before a release can proceed (#1814).
- Added a scrubadub adapter with `to_canonical()`/`from_canonical()` span
  conversion and canonical label mapping for scrubadub's core `Filth` types
  (including the `en_US`/`en_GB` locale detectors), splitting `credential`
  matches into separate `USERNAME`/`PASSWORD` entities using scrubadub's
  named regex groups, flattening scrubadub overlap wrappers without label loss,
  and losslessly recombining credential matches on the return trip. Scoreless
  scrubadub spans default to fallback priority during OpenMed arbitration.
  scrubadub stays an optional `scrubadub` extra, and the adapter is
  registered lazily as `scrubadub` in `openmed.interop` (#281).
- Added a full Russian (`ru`) PII language pack, including Cyrillic date,
  phone, postal-index, and street-address patterns, SNILS (insurance account
  number) and OMS (health-insurance policy number) validators with
  checksum-backed surrogates, and service/SDK wiring. Russian uses the
  documented multilingual default-model placeholder until dedicated weights
  ship; the release-wide supported PII language-code allow-list now covers
  34 codes (#1860).
- Added opt-in token-level language identification for Hinglish clinical text,
  with exact offset-only decisions, deterministic local fallback routing,
  optional caller-supplied model hooks, and synthetic token-accuracy and
  de-identification recall gates (#1490).
- Added an offline, native ARM64 SMS-scale INT8 latency benchmark with a
  committed synthetic corpus, exact model artifact provenance, aggregate
  p50/p95/throughput/peak-RSS reporting, a Raspberry Pi 5 target envelope, and
  a CI gate that fails regressions beyond the permitted 20% tolerance (#1456).
- Added opt-in Simplified/Traditional Chinese normalization through OpenCC,
  including Taiwan and Hong Kong conversion configs, mixed-variant detection,
  and offset-preserving span projection back to original text (#1467).
- Added source-aligned Chinese numeral parsing for everyday and financial
  forms, valid year/month/day normalization, and contextual Chinese date,
  medical-record identifier, and clinical-quantity PII patterns (#1469).
- Added a Swahili README and an African developer onboarding guide covering
  bandwidth-aware model sizing and offline setup, POPIA/NDPA policy pointers,
  OpenMRS FHIR and DHIS2 Tracker recipes, community links, and shared
  translation-drift enforcement (#1455).
- Added an offline-first `openmed models size` command with committed download,
  disk, and peak-RAM estimates, cache-aware remaining bytes, per-task bandwidth
  recommendations, JSON output, and explicitly opt-in remote refinement (#1453).
- Added an opt-in, offline FHIR R4 profile checker for locally supplied WHO
  SMART Guidelines implementation-guide packages, including cardinality,
  fixed-value, locally enumerable binding, identifier/category slice, and
  post-de-identification conformance checks (#1451).
- Added local, structure-preserving de-identification for ODK Central,
  CommCare HQ, and KoBoToolbox JSON/CSV form exports, including XForm path
  semantics, repeat fidelity, safe unknown-text handling, geopoint
  generalization, and value-free policy manifests (#1450).
- Added an opt-in OpenHIM de-identification mediator with authenticated
  registration and heartbeats, FHIR and text transformation envelopes,
  byte-preserving opaque pass-through, and an offline container smoke fixture
  for deployment inside an HIE trust boundary (#1448).
- Added data-driven African healthcare-context safety-sweep terms for named
  facilities, mobile-money references, and context-gated ethnic affiliations,
  with non-keep defaults across the initial African policy profiles and
  synthetic no-leak fixtures (#1447).
- Added PHI-free, hash-verifiable Africa data-residency attestations for audited
  local de-identification runs, with data-driven jurisdiction wording, exact
  policy and model provenance, conservative captured offline evidence, a public
  JSON Schema, and an offline deployment and review guide (#1446).
- Added an Igbo (`ig`) PII pack for Nigerian clinical text with NFC, NFD, and
  unmarked context support, native `ig_NG` surrogates, shared Nigerian NIN and
  phone patterns, and grapheme-safe replacement of dot-below names (#1441).
- Added a Yoruba (`yo`) PII pack with NFC, NFD, and unmarked context support,
  native `yo_NG` surrogates, and grapheme-safe normalized span remapping and
  replacement boundaries for stacked dot-below and tone marks (#1440).
- Added a deterministic Hausa (`ha`) PII pack for Boko and numeric Ajami text,
  including Nigerian NINs, Nigerian and Nigerien phone numbers, exact-offset
  native-digit matching, `ha_NG` surrogates, and Arabic-script arbitration
  without claiming Ajami lexical coverage (#1439).
- Added build-generated `llms.txt` and `llms-full.txt` documentation feeds with
  curated quickstart, API, de-identification, agent, MCP, and REST coverage,
  plus strict local and Pages build checks (#1787).
- Added character-offset Chinese and Hindi clinical relation extraction over
  existing multilingual NER spans, including the versioned 44-predicate CMeIE
  mapping, constrained graph decoding, assertion propagation, synthetic gold,
  and distinct per-language relation F1 reporting (#1205).
- Added a Prefect integration with a `deidentify_file_task` task and a
  `deidentify_dataset_flow` flow that fan the local dataset redaction runner
  over lists of files and return PHI-free count summaries. Prefect stays an
  optional `prefect` extra, and the adapter is registered lazily as
  `prefect` in `openmed.interop` (#471).
- Added a deterministic radiology report parser that separates findings,
  impression, and recommendation text with provenance spans, captures only
  explicitly stated BI-RADS or Lung-RADS categories, and includes synthetic
  offline accuracy gates (#1838).
- Added a deterministic radiology-finding extractor that binds laterality,
  measured size, and anatomic location with per-field provenance, supports
  caller-supplied offline RadLex JSON mappings, and includes a synthetic
  finding-tuple-F1 gate (#1837).
- Added a deterministic, offline ISO 15919 transliteration pivot for nine Indic
  scripts, ITRANS and Harvard-Kyoto parsing, offset-preserving romanization,
  and cross-script person-name linkage in surrogate vaults (#1483).
- Added an offline Vietnamese (`vi`) PII language pack with context-gated CCCD
  and legacy CMND detection, Vietnamese dates, phone numbers, addresses and
  five-digit postal codes, plus `vi_VN` surrogates and a synthetic golden
  fixture (#819).
- Added region-qualified Arabic Faker locales (`ar-SA`, `ar-AE`, `ar-JO`,
  `ar-PS`, and explicit `ar-EG`) so Gulf and Levant text receives in-region
  surrogates; bare `ar` still defaults to `ar_EG`. Locales missing from the
  installed Faker fall back to `ar_EG` with a one-time warning, and
  `list_regional_locales('ar')` enumerates the supported tags (#483).
- Added curated conceptual surrogate locales for Senegal, Côte d’Ivoire,
  Cameroon, Mozambique, and Angola (`fr_SN`, `fr_CI`, `fr_CM`, `pt_MZ`, and
  `pt_AO`), including in-country names, addresses, cities, phone formats, and
  context-only Senegal CNI and Angola BI detection. Arabic regional overrides
  now also document `ar-DZ` and `ar-MA`; unavailable Faker backends retain the
  existing one-time-warning fallback to `ar_EG` (#1443).
- Added conservative Egypt PDPL and Morocco Law 09-08 policy profiles with
  complete mask action maps, no reversible mappings, mandatory safety sweeps,
  declarative `ar_EG`/`ar_MA` clinical identifier formats, and a decision-support
  compliance checklist covering sensitive-data and transfer controls (#1444).
- Added a release evidence job that keylessly signs each wheel and source
  distribution with Sigstore and attaches the SLSA provenance bundle, the
  release artifact digest manifest, and the Sigstore bundles to the tagged
  GitHub release, so a release can be verified offline without the GitHub
  attestation API. Evidence generation stays best effort and cannot gate the
  PyPI upload, but evidence that is produced must verify against the signing
  workflow identity and the release commit before it is attached (#1540).
- Added a Hungarian (`hu`) national-ID-only PII pack with validator-backed TAJ
  detection, `hu_HU` locale-aware synthetic surrogates, Hungarian date, phone,
  address, and postcode patterns, and an offline synthetic golden fixture
  (#816).
- Added a Czech (`cs`) national-ID-only PII pack with validator-backed rodné
  číslo detection, Czech date, phone, address, and postcode cues, `cs_CZ`
  locale-aware synthetic surrogates, and an offline synthetic golden fixture
  ([#815](https://github.com/maziyarpanahi/openmed/issues/815)).
- Added a release run-ledger builder that records, per family, which candidate
  artifact was published under which gate decision, binding the artifact digest
  to a recomputed `GateReport` hash so a published artifact provably passed the
  gate it claims. Non-`RELEASABLE` families are quarantined with no publish
  target, the run outcome is reconstructable offline from
  `gates/release_runs.jsonl`, and the ledger carries only identifiers and
  hashes. Adds `compute_canonical_payload_hash()` to `openmed.core.repro_hash`
  as the generic counterpart to the training-shaped
  `compute_reproducibility_hash()` (#1805).

### Changed

- Made the language-pack catalog the shared source of truth for runtime,
  service, registry, fixture, documentation, and CLI capability reporting.
- Added uniform CLI JSON output and error envelopes and strengthened
  model-download, manifest-signature, provenance, SBOM, secret-scan, and
  dependency-policy enforcement.
- Added the `DEVICE` canonical clinical label. Consumers that treat canonical
  labels as a closed enum must add the new value before adopting v2.
- Added optional extras for Chinese, Indic, language identification, integrity
  verification, OpenMRS, scrubadub, Prefect, scispaCy, and QuickUMLS; raised
  the optional MCP runtime floor to the v1.27 API line.

### Compatibility

- Preserved all public Python symbols from `v1.9.1`; the static API comparison
  records 6,050 additions, no removals or narrowed signatures, and no newly
  deprecated symbols.
- Preserved the existing REST/OpenAPI path and schema set. Swift, Android, npm,
  service, configuration, and serialized evidence changes are additive except
  for closed-enum consumers that must recognize `DEVICE`.
- Preserved the documented root imports, including `OpenMedConfig`,
  `analyze_text`, `deidentify`, and `extract_pii`.

### Fixed

- Corrected compact Indic segmenter licensing to the valid SPDX `ICU`
  identifier, pinned the immutable ICU 57.1 source revision, retained the full
  source copyright and permission notice in Python distributions and standalone
  model bundles, and added fail-closed Python, Swift, and release-policy
  validation.
- Corrected PharmaDetect medication boundaries and optional precision
  filtering, contrastive-clause experiencer scope, radiology span and
  laterality binding, cross-platform path handling, and model-loader behavior
  across stale caches and low-memory environments.
- Allowed explicitly selected models to run with deterministic pattern-only
  language packs while keeping the no-default-model path fail closed.
- Restored direct Hub-ID loading for pre-manifest MLX artifacts that carry
  trusted converter markers, kept local PyTorch privacy-filter snapshots on
  Torch, and continued to reject unmarked bundles.
- Root-anchored Hatch build patterns so wheel and source distributions cannot
  absorb nested local worktrees or workspace-control files.
- Raised the optional spaCy integration to 3.8.9+, isolated its NumPy 1.x ABI
  route from incompatible ONNX combinations, and resolved factory type
  annotations before spaCy's Pydantic-backed config validation.
- Stabilized the long-input and arbitrary-text de-identification fuzz
  properties across slower CI platforms by keeping their deterministic example
  budgets and safety assertions while leaving performance enforcement to the
  dedicated latency and throughput gates.

### Security

- Added telemetry-off-by-default enforcement, mixed-script and confusable PII
  defenses, no-raw-PHI evidence formats, integrity-checked model downloads,
  tamper-evident audit chains, consent and data-use enforcement, and
  reproducible release evidence.
- Updated vulnerable locked dependencies and kept release images, Python and
  npm artifacts, Android coordinates, and signed evidence on independent,
  fail-closed validation paths.
- Required ONNX 1.21+ for ONNX-producing optional routes, refreshed the
  universal dependency lock to the fixed ONNX line, and excluded generated
  SBOM, audit, vulnerability, and JavaScript dependency artifacts from Docker
  build contexts so local evidence and development dependencies cannot
  contaminate service images or image scans.

### Complete commit and pull-request inventory

The audited `1ab2eca4cc89..6525adb5722c` range contains 539 commits and 197 merged pull requests. The ledger below is generated from exact Git ancestry; pull-request entries include every branch commit reachable through their merge commit, while direct and integration commits remain explicit.

The final changelog-only commit that records this ledger is represented by this inventory section itself; a commit cannot contain its own content-derived SHA.

<details>
<summary>Merged pull requests and their included commits</summary>

- [#1547](https://github.com/maziyarpanahi/openmed/pull/1547) feat: add full-width/half-width normalization with offset preservation (5 audited commits)
  - `4d2eb1d77321` feat: add full-width/half-width normalization with offset preservation
  - `81237954a3c7` fix: register cjk_width_convention in OpenMedConfig.from_dict
  - `8710f526dbfc` Merge current master into PR #1547
  - `a6663eff65db` fix: integrate CJK width normalization into PII detection
  - `413db39b2468` Merge pull request #1547 from pardeep-singh/pardeep/issue1468-zh-width-normalize
- [#1548](https://github.com/maziyarpanahi/openmed/pull/1548) feat: add Indic native-digit folding with offset preservation (6 audited commits)
  - `d9dde39fa33d` feat: add Indic native-digit folding with offset preservation
  - `f398af89c4d0` Merge current master into PR #1548
  - `081e817a84b1` Merge PR #1547 normalization integration into PR #1548
  - `211f93fa0642` fix: integrate Indic digit folding into PII detection
  - `240557c8cb74` Merge current master into PR #1548 after #1547
  - `56e05d7c0fb1` Merge pull request #1548 from pardeep-singh/pardeep/issue1485-indic-numerals
- [#1596](https://github.com/maziyarpanahi/openmed/pull/1596) feat: add Unified Social Credit Code recognizer and MOD-31-3 validator (5 audited commits)
  - `614bda8ec16c` feat: add Unified Social Credit Code recognizer and MOD-31-3 validator
  - `f27a75c169a3` Merge current master into PR #1596
  - `ba9ccb5769ea` fix: harden Unified Social Credit Code handling
  - `5ec3721d0e8f` Merge current master into PR #1596 after prior merges
  - `b7b0e0d4ff49` Merge pull request #1596 from pardeep-singh/pardeep/issue1476-uscc-recognizer
- [#1595](https://github.com/maziyarpanahi/openmed/pull/1595) feat(ner): add pulmonology domain with spirometry and respiratory labels (3 audited commits)
  - `cb2445b92b4b` feat(ner): add pulmonology domain with spirometry and respiratory labels
  - `3b3e90b61a63` Merge current master into PR #1595
  - `23c1e3c7dfe8` Merge pull request #1595 from PouyanJay/feat/pulmonology-domain-labels
- [#1592](https://github.com/maziyarpanahi/openmed/pull/1592) feat: add Estonian (et) PII language pack with isikukood validator (6 audited commits)
  - `a3506aa1e08a` feat: add Estonian (et) PII language pack with isikukood validator
  - `9606fa9518ad` Merge current master into PR #1592
  - `b0f2253a06c1` fix: align Estonian personal-code validation
  - `60615e797776` Merge remote-tracking branch 'origin/master' into review/pr-1592
  - `c7c9ccdebca7` fix: reject non-string Estonian codes
  - `5e66ceb95ec3` Merge pull request #1592 from PouyanJay/feat/estonian-isikukood-pii
- [#1593](https://github.com/maziyarpanahi/openmed/pull/1593) feat: add Hungarian TAJ language pack (9 audited commits)
  - `42d86399d753` feat: add Hungarian TAJ language pack
  - `705414f0449c` test: expose Hungarian TAJ generator
  - `4cfab5d63bb9` Merge current master into PR #1593
  - `022ef0574907` fix: harden Hungarian TAJ handling
  - `a4adcb8ce46f` Merge remote-tracking branch 'origin/master' into review/pr-1593
  - `8efee76aef71` Merge PR #1592 integration into PR #1593
  - `b36854fb939f` Merge branch 'review/pr-1592' into review/pr-1593
  - `97c8cf13ace1` Merge remote-tracking branch 'origin/master' into review/pr-1593
  - `abb671812926` Merge pull request #1593 from thangldw/feat/hungarian-taj-language-pack
- [#1597](https://github.com/maziyarpanahi/openmed/pull/1597) feat: add Serbian (sr) PII language pack with JMBG validator (8 audited commits)
  - `baf84a547829` feat: add Serbian (sr) PII language pack with JMBG validator
  - `729147ba9173` Merge current master into PR #1597
  - `e391fd08a907` fix: enforce strict Serbian JMBG shape
  - `519740766194` Merge PR #1593 integration into PR #1597
  - `e716e0b992e2` Merge branch 'review/pr-1593' into review/pr-1597
  - `dc068af35f67` Merge remote-tracking branch 'origin/master' into review/pr-1597
  - `875236ad3f74` Merge remote-tracking branch 'origin/master' into review/pr-1597
  - `ae188fe01921` Merge pull request #1597 from PouyanJay/feat/serbian-jmbg-pii
- [#1598](https://github.com/maziyarpanahi/openmed/pull/1598) feat: add Croatian (hr) PII language pack with OIB validator (8 audited commits)
  - `2c23eca49408` feat: add Croatian (hr) PII language pack with OIB validator
  - `217cd4779a6a` Merge current master into PR #1598
  - `0655fbf88e1a` fix: harden Croatian OIB handling
  - `eb38fc903554` Merge PR #1597 integration into PR #1598
  - `048249f82327` Merge remote-tracking branch 'origin/master' into review/pr-1598
  - `d7a8abb7a885` Merge remote-tracking branch 'origin/master' into review/pr-1598
  - `e4ec9ee962cf` Merge remote-tracking branch 'origin/master' into review/pr-1598
  - `4ce92e3e9e82` Merge pull request #1598 from PouyanJay/feat/croatian-oib-pii
- [#1599](https://github.com/maziyarpanahi/openmed/pull/1599) feat: add Bulgarian (bg) PII language pack with EGN validator (9 audited commits)
  - `a1b37c2c4088` feat: add Bulgarian (bg) PII language pack with EGN validator
  - `a7ef18421da3` Merge branch 'master' into review/pr-1599
  - `fb569c99a1f9` fix: enforce strict Bulgarian EGN shape
  - `137af1344e83` Merge PR #1598 integration into PR #1599
  - `854339246f93` Merge remote-tracking branch 'origin/master' into review/pr-1599
  - `82bbd143bee6` Merge remote-tracking branch 'origin/master' into review/pr-1599
  - `700b77f11b02` Merge remote-tracking branch 'origin/master' into review/pr-1599
  - `292bd9342382` Merge remote-tracking branch 'origin/master' into review/pr-1599
  - `e6919c6d1fd4` Merge pull request #1599 from PouyanJay/feat/bulgarian-egn-pii
- [#1600](https://github.com/maziyarpanahi/openmed/pull/1600) feat: add Finnish (fi) PII language pack with HETU validator (10 audited commits)
  - `2a758d6092e1` feat: add Finnish (fi) PII language pack with HETU validator
  - `3401354a6816` Merge branch 'master' into review/pr-1600
  - `979b924fe551` fix: harden Finnish HETU validation
  - `ae12d3b6441d` Merge PR #1599 integration into PR #1600
  - `76db11b978ae` Merge remote-tracking branch 'origin/master' into review/pr-1600
  - `9011c9cd8f93` Merge remote-tracking branch 'origin/master' into review/pr-1600
  - `16331a268132` Merge remote-tracking branch 'origin/master' into review/pr-1600
  - `defd1bd228eb` Merge remote-tracking branch 'origin/master' into review/pr-1600
  - `cda1e865f7db` Merge remote-tracking branch 'origin/master' into review/pr-1600
  - `ee9d5189f375` Merge pull request #1600 from PouyanJay/feat/finnish-hetu-pii
- [#1602](https://github.com/maziyarpanahi/openmed/pull/1602) feat: add Czech (cs) PII language pack with rodne cislo validator (5 audited commits)
  - `d2d9d8aad070` feat: add Czech (cs) PII language pack with rodne cislo validator
  - `d03663555e09` Merge master into Czech PII language pack
  - `a8539f11bb3a` feat(pii): expand Czech locale coverage and regression tests
  - `012021d20852` fix(pii): finalize Czech language pack validation
  - `291f40ec2562` Merge pull request #1602 from PouyanJay/feat/czech-rodne-cislo-pii
- [#1612](https://github.com/maziyarpanahi/openmed/pull/1612) Fix/social cards fix (16 audited commits)
  - `48cfe1c69677` Delete apple-touch-180.html
  - `d5e62412fd60` Delete avatar-circle-400.html
  - `11e53def2d66` Delete avatar-linkedin-300.html
  - `7790f60106fb` Delete avatar-square-512.html
  - `14c1cf13fbbe` Delete favicon-64.html
  - `ce6bf7369b72` Delete github-social.html
  - `ac891cf1a5f6` Delete hf-card.html
  - `e15591ccd4fc` Delete og.html
  - `a949b8a8d5dd` Delete readme-banner.html
  - `cd444f67a0b8` Delete x-header.html
  - `1cff6d19b7d1` Update hf-card.png
  - `0615a4e9cc38` Update og.png
  - `262dc2abe637` Update readme-banner.png
  - `5a02809a5eec` Update x-header.png
  - `f667dad4f3dc` fix: remove deleted social card test target
  - `c2b582f893ce` Merge pull request #1612 from maziyarpanahi/fix/social-cards-fix
- [#1617](https://github.com/maziyarpanahi/openmed/pull/1617) test(security): add telemetry-off-by-default enforcement guard (OM-099) (2 audited commits)
  - `4fe919994d4e` test(security): add telemetry-off-by-default enforcement guard
  - `981134bd9c76` Merge pull request #1617 from PouyanJay/feat/no-telemetry-guard
- [#1613](https://github.com/maziyarpanahi/openmed/pull/1613) feat(android): add EntityPrediction description and OpenMedSpan data model (3 audited commits)
  - `1a7d40213f98` feat(android): add EntityPrediction description and OpenMedSpan data model
  - `f9e0429bc4db` fix(android): match Swift half-even rounding in EntityPrediction.toString
  - `aac3019394ce` Merge pull request #1613 from PouyanJay/feat/android-entityprediction-openmedspan
- [#1618](https://github.com/maziyarpanahi/openmed/pull/1618) test: cover help for every CLI command (2 audited commits)
  - `8535b504b2d0` test: cover help for every CLI command
  - `12aae0364648` Merge pull request #1618 from ShiHuiwen-creat/test/485-cli-help-coverage
- [#1614](https://github.com/maziyarpanahi/openmed/pull/1614) fix(clinical): scope experiencer cues across contrastive clauses (#277) (4 audited commits)
  - `a7fc761dd641` fix(clinical): scope experiencer cues across contrastive clauses
  - `a556bf303aac` docs(clinical): note the contrastive-clause terminator set is intentional
  - `00eb7e0a92b9` fix: cover FHx experiencer cue
  - `25765c0019b5` Merge pull request #1614 from PouyanJay/feat/experiencer-context-axis
- [#1615](https://github.com/maziyarpanahi/openmed/pull/1615) docs: add per-language PII de-identification guide (3 audited commits)
  - `bd91e1fe1afe` docs: add per-language PII de-identification guide
  - `05a22712351a` style: format language docs coherence test
  - `384282bc6f2d` Merge pull request #1615 from cycsmail/docs-per-language-pii-guide-287
- [#1608](https://github.com/maziyarpanahi/openmed/pull/1608) docs: decide and document the on-device Android tokenization strategy (2 audited commits)
  - `719e0cfdaee7` docs: decide and document the on-device Android tokenization strategy
  - `e3644bdbead3` Merge pull request #1608 from PouyanJay/docs/android-tokenization
- [#1606](https://github.com/maziyarpanahi/openmed/pull/1606) docs: add Android quickstart covering setup, model load, and redaction (2 audited commits)
  - `132826d2d6c5` docs: add Android quickstart covering setup, model load, and redaction
  - `d45635306acb` Merge pull request #1606 from PouyanJay/docs/android-quickstart
- [#1603](https://github.com/maziyarpanahi/openmed/pull/1603) feat: add Greek (el) PII language pack with AMKA validator (2 audited commits)
  - `4c115aad70c4` feat: add Greek (el) PII language pack with AMKA validator
  - `079a8f8c2ea2` Merge pull request #1603 from PouyanJay/feat/greek-amka-pii
- [#1605](https://github.com/maziyarpanahi/openmed/pull/1605) feat: add Portuguese NIF validator distinct from Brazilian CPF (2 audited commits)
  - `1f7903005271` feat: add Portuguese NIF validator distinct from Brazilian CPF
  - `b71f382c0261` Merge pull request #1605 from PouyanJay/feat/portuguese-nif-validator
- [#1616](https://github.com/maziyarpanahi/openmed/pull/1616) test(eval): add per-language i18n golden fixtures for all wired languages (4 audited commits)
  - `bd65981f23b7` test(eval): add per-language i18n golden fixtures for wired languages
  - `107607449f4f` test: complete multilingual golden fixtures
  - `2256fa941576` Merge master into multilingual fixture update
  - `bea669d76c99` Merge pull request #1616 from PouyanJay/feat/i18n-golden-fixtures-supported
- [#1604](https://github.com/maziyarpanahi/openmed/pull/1604) feat: sign release distributions and attach verifiable evidence (4 audited commits)
  - `c31ba257ccbd` feat: sign release distributions and attach verifiable evidence
  - `7653158682b4` Merge remote-tracking branch 'origin/master' into maintainer/pr-1604-followup
  - `7ba52f9af461` fix: require complete release evidence
  - `abe12f6a2a7d` Merge pull request #1604 from DrVelvetFog/security/attach-release-provenance-and-verify-docs
- [#1549](https://github.com/maziyarpanahi/openmed/pull/1549) feat(locales): add regional Arabic Faker-locale overrides (OM-285) (6 audited commits)
  - `44c4c44adc51` feat(locales): add regional Arabic Faker-locale overrides (OM-285)
  - `eb2ceac94358` Merge branch 'master' into feat/ar-regional-locales-om285
  - `218bcb3467b6` Merge master into regional locale update
  - `8740c7687406` Merge remote-tracking branch 'origin/master' into maintainer/pr-1549-followup
  - `7de01dbe49fa` Merge remote-tracking branch 'origin/master' into maintainer/pr-1549-followup
  - `aba65fe93c2e` Merge pull request #1549 from chawki-nasrallah/feat/ar-regional-locales-om285
- [#1601](https://github.com/maziyarpanahi/openmed/pull/1601) feat: add Vietnamese PII language pack (5 audited commits)
  - `1f5edb88c5b8` feat: add Vietnamese PII language pack
  - `93d2b67ae140` fix: align Vietnamese CCCD validation with current law
  - `425b79d736c9` Merge master into Vietnamese PII update
  - `fe26421f80c0` Merge commit 'refs/pr-review/1549' into maintainer/pr-1601-followup
  - `0050e1410cdd` Merge pull request #1601 from thangldw/feat/vietnamese-pii-language-pack
- [#687](https://github.com/maziyarpanahi/openmed/pull/687) fix: raise TypeError for malformed policy argument types (5 audited commits)
  - `ced09f8839d8` fix: raise TypeError for malformed policy argument types
  - `550af1ae1492` Merge remote-tracking branch 'origin/master' into fix/policy-type-validation
  - `8344228d758d` test: cover policy profile error guidance
  - `9662c4acb2dd` Merge current master into policy type validation
  - `43c7e8e0a461` Merge pull request #687 from abdouloued/fix/policy-type-validation
- [#1611](https://github.com/maziyarpanahi/openmed/pull/1611) feat: add pediatrics growth-parameter domain to NER model and labels map (4 audited commits)
  - `1bf2b95ddd41` feat: pediatrics growth-parameter domain to NER model and labels map
  - `b5cca3a9de52` Merge remote-tracking branch 'origin/master' into review-1611-20260718
  - `1c96952ba827` fix: polish pediatrics growth metadata
  - `ba9407e8fb57` Merge pull request #1611 from mrfeathers/feature/om-896-pediatrics-labels
- [#1702](https://github.com/maziyarpanahi/openmed/pull/1702) docs/examples: add synthetic datasets walkthrough (2 audited commits)
  - `d7c49a4afb21` Add synthetic datasets walkthrough example
  - `30a375473013` Merge pull request #1702 from otmanm/codex/om-281-datasets-walkthrough
- [#1697](https://github.com/maziyarpanahi/openmed/pull/1697) feat: add inter-annotator agreement metrics for extraction gold sets (3 audited commits)
  - `0942b32b28a6` feat: add inter-annotator agreement metrics for extraction gold sets
  - `3ab7912b08b3` fix: complete span-overlap agreement coverage
  - `e3eb2801bd5c` Merge pull request #1697 from pardeep-singh/pardeep/issue1317-inter-annotator-agreement
- [#1698](https://github.com/maziyarpanahi/openmed/pull/1698) feat: add synthetic multi-annotator gold corpus and consensus loader (3 audited commits)
  - `0102bf1f3cac` feat: add synthetic multi-annotator gold corpus and consensus loader
  - `b9953896be6a` fix: preserve annotator relation evidence
  - `1e48420df8f1` Merge pull request #1698 from pardeep-singh/pardeep/issue1318-consensus-corpus
- [#1700](https://github.com/maziyarpanahi/openmed/pull/1700) feat: add gold-corpus quality report and evidence-bundle output (5 audited commits)
  - `a61e5bdb2625` Merge branch 'pardeep/issue1318-consensus-corpus' into pardeep/issue1321-quality-report
  - `25a60961b668` feat: add gold-corpus quality report and evidence-bundle output
  - `9ffa461aa779` Merge master into pardeep/issue1321-quality-report
  - `fb1c2d75b8cc` fix: report annotator relation agreement
  - `d3625ef85e90` Merge pull request #1700 from pardeep-singh/pardeep/issue1321-quality-report
- [#1716](https://github.com/maziyarpanahi/openmed/pull/1716) feat: add Prefect task and flow for batch de-identification (3 audited commits)
  - `195c09c9b267` feat: add Prefect task and flow for batch de-identification
  - `27a5ac11c19c` fix: harden Prefect batch integration
  - `6a6f3acca788` Merge pull request #1716 from RonitGandhi/fix/issue-471
- [#1746](https://github.com/maziyarpanahi/openmed/pull/1746) feat: add flowsheet and vitals time-series structurer (3 audited commits)
  - `29f991e742a9` feat: add flowsheet and vitals time-series structurer
  - `505fe34b5efe` fix: complete flowsheet continuation handling
  - `76268507702f` Merge pull request #1746 from pardeep-singh/pardeep/issue941-flowsheet
- [#1744](https://github.com/maziyarpanahi/openmed/pull/1744) feat: add lab-panel structurer mapping results into analyte rows (4 audited commits)
  - `ddf40bb96daf` feat: add lab-panel structurer mapping results into analyte rows
  - `dc24b8593de0` Merge master into pardeep/issue940-lab-panels
  - `34ce90783509` fix: complete lab panel report parsing
  - `9d9dc19912a1` Merge pull request #1744 from pardeep-singh/pardeep/issue940-lab-panels
- [#1743](https://github.com/maziyarpanahi/openmed/pull/1743) feat: add portable Agent Skills catalog for building with OpenMed (1 audited commit)
  - `1623bf04c1dd` feat: add portable Agent Skills catalog for building with OpenMed (#1743)
- [#1778](https://github.com/maziyarpanahi/openmed/pull/1778) test: locate py.typed through importlib.resources (2 audited commits)
  - `cdc195321c2e` test: locate py.typed as package resource
  - `d60a6f82ee44` Merge pull request #1778 from lntutor/feat/py-typed-254
- [#1840](https://github.com/maziyarpanahi/openmed/pull/1840) fix: format skills catalog test (2 audited commits)
  - `a38f7c8c78ce` fix: format skills catalog test
  - `2f0cbbaf22f8` Merge pull request #1840 from maziyarpanahi/fix/skills-catalog-format
- [#1755](https://github.com/maziyarpanahi/openmed/pull/1755) docs: add v1 to v2 migration guide (5 audited commits)
  - `ebb19df3676e` docs: add v1 to v2 migration guide
  - `e87bae08272f` Merge remote-tracking branch 'origin/master' into review/pr-1755
  - `ddb01ef4226f` docs: correct v2 migration history
  - `08f866c7965e` Merge remote-tracking branch 'origin/master' into review/pr-1755
  - `dedd914832a8` Merge pull request #1755 from lntutor/docs/v1-v2-migration-301
- [#1762](https://github.com/maziyarpanahi/openmed/pull/1762) docs: define detector plugin SDK stability (4 audited commits)
  - `19fbdfb6fb87` docs: define detector plugin SDK stability
  - `712385d3a948` Merge remote-tracking branch 'origin/master' into review/pr-1762
  - `85477c699ca6` docs: fix detector example span
  - `cde710f8e9e9` Merge pull request #1762 from lntutor/docs/plugin-sdk-stability-1327
- [#1586](https://github.com/maziyarpanahi/openmed/pull/1586) Add language pack registry foundation (6 audited commits)
  - `8b5a9ad6fdb6` Add language pack registry foundation
  - `c5fadb9512ca` fix: defer optional model imports
  - `027bd0ad4b0d` Merge remote-tracking branch 'origin/master' into review/pr-1586
  - `45f2b27c4285` fix: scope language pack foundation
  - `a89626b03300` Merge remote-tracking branch 'origin/master' into review/pr-1586
  - `6736c213b175` Merge pull request #1586 from maziyarpanahi/feature/om-678-language-pack-plugin-framework
- [#1761](https://github.com/maziyarpanahi/openmed/pull/1761) feat: add MCP console entry point (3 audited commits)
  - `950f977c4b9f` feat: add MCP console entry point
  - `afa170d9d3b5` Merge remote-tracking branch 'origin/master' into review/pr-1761
  - `4488346765e2` Merge pull request #1761 from lntutor/feat/mcp-console-clients-1739
- [#1844](https://github.com/maziyarpanahi/openmed/pull/1844) feat: make language packs source of truth (3 audited commits)
  - `94de85e2f278` feat: adapt language maps to registry
  - `ae813ab0c1c5` Merge remote-tracking branch 'origin/master' into feature/language-pack-adapters-1583
  - `e4922c631630` Merge pull request #1844 from maziyarpanahi/feature/language-pack-adapters-1583
- [#1780](https://github.com/maziyarpanahi/openmed/pull/1780) feat(cli): uniform --json output, error envelopes, and a tool-schema drift guard (6 audited commits)
  - `25f1722ab551` feat(cli): add uniform --json output, error envelopes, and a tool-schema drift guard
  - `6b9ebe6732af` Merge remote-tracking branch 'origin/master' into review/pr-1780
  - `aec3f342009f` fix: complete CLI JSON error handling
  - `754715ba9db0` Merge remote-tracking branch 'origin/master' into review/pr-1780
  - `b1c9ebf59836` Merge remote-tracking branch 'origin/master' into review/pr-1780
  - `f3c9745053b6` Merge pull request #1780 from PouyanJay/feat/cli-json-uniform
- [#1779](https://github.com/maziyarpanahi/openmed/pull/1779) feat(core): add language-pack coherence validation and capability coverage (6 audited commits)
  - `2239d923e62b` feat(core): add language-pack coherence validation and capability coverage
  - `52f21a10655b` Merge branch 'feature/language-pack-adapters-1583' into review/pr-1779
  - `8bee055e5a4d` fix: harden language pack coherence
  - `2da34471ec5c` Merge remote-tracking branch 'origin/master' into review/pr-1779
  - `83754a07dc18` Merge remote-tracking branch 'origin/master' into review/pr-1779
  - `142e99aac33d` Merge pull request #1779 from PouyanJay/feat/language-pack-coherence
- [#1845](https://github.com/maziyarpanahi/openmed/pull/1845) docs: add Windows uv installation steps (2 audited commits)
  - `fa9319010dff` docs: add Windows uv installation steps
  - `973dc3484c48` Merge pull request #1845 from maziyarpanahi/agent/windows-uv-install-docs
- [#1850](https://github.com/maziyarpanahi/openmed/pull/1850) build: consolidate dependency updates (2 audited commits)
  - `7631f08b23b6` build: consolidate dependency updates
  - `91a2fe0ae6a9` Merge pull request #1850 from maziyarpanahi/chore/dependency-refresh-july-2026
- [#1839](https://github.com/maziyarpanahi/openmed/pull/1839) feat: generate llms.txt and llms-full.txt (5 audited commits)
  - `0cef3e621c80` feat: generate llms.txt and llms-full.txt as requested in #1787
  - `62d60213b203` Merge origin/master into fix-llms-txt
  - `a07077d2d9cc` docs: generate LLM documentation feeds
  - `dad3f6f2837e` build: update Pillow security lock
  - `e380dcf7f355` Merge pull request #1839 from vamshiss/fix-llms-txt
- [#1566](https://github.com/maziyarpanahi/openmed/pull/1566) feat: add offset-safe Indic Unicode normalization (1 audited commit)
  - `8604ed52c49f` feat: add offset-safe Indic Unicode normalization (#1566)
- [#1573](https://github.com/maziyarpanahi/openmed/pull/1573) Add Indic Unicode script routing metadata (1 audited commit)
  - `84fc7fa537fa` feat: add Indic script routing metadata (#1573)
- [#1587](https://github.com/maziyarpanahi/openmed/pull/1587) Script-aware span decoder for no-whitespace CJK and grapheme-cluster Indic (1 audited commit)
  - `2f087f039e0c` feat: add script-aware grapheme span refinement (#1587)
- [#1588](https://github.com/maziyarpanahi/openmed/pull/1588) Non-Latin-script leakage evaluation harness with per-script recall floors (1 audited commit)
  - `4e3906199439` feat: add script-stratified leakage gates (#1588)
- [#1558](https://github.com/maziyarpanahi/openmed/pull/1558) Add pluggable Chinese word segmentation (1 audited commit)
  - `7277a1fe18b6` feat: add pluggable Chinese word segmentation (#1558)
- [#1669](https://github.com/maziyarpanahi/openmed/pull/1669) Defend de-identification against confusable and mixed-script evasion (1 audited commit)
  - `d472a38a8f35` fix: block confusable mixed-script PII evasion (#1669)
- [#1665](https://github.com/maziyarpanahi/openmed/pull/1665) Add token- and document-level language routing (1 audited commit)
  - `1a2ae86dad70` feat: add token- and document-level language routing (#1665)
- [#1563](https://github.com/maziyarpanahi/openmed/pull/1563) Resident ID (居民身份证) recognizer, MOD-11-2 validator, and locale-correct surrogate generator (1 audited commit)
  - `c0435ebf7f24` feat: add Chinese Resident ID protection (#1563)
- [#1564](https://github.com/maziyarpanahi/openmed/pull/1564) Add Chinese personal-name detection and locale-correct surrogates (1 audited commit)
  - `5858d32952b4` feat: add Chinese name detection and surrogates (#1564)
- [#1565](https://github.com/maziyarpanahi/openmed/pull/1565) China PIPL de-identification policy profile (1 audited commit)
  - `85fdacdd6740` feat: add China PIPL policy profile (#1565)
- [#1575](https://github.com/maziyarpanahi/openmed/pull/1575) Add India DPDP Act de-identification policy profile (1 audited commit)
  - `5ae1fa3a363e` feat: add India DPDP policy profile (#1575)
- [#1576](https://github.com/maziyarpanahi/openmed/pull/1576) India ABDM/ABHA-aware health-record de-identification mode (1 audited commit)
  - `93959a225c0b` feat: add India ABDM de-identification mode (#1576)
- [#1620](https://github.com/maziyarpanahi/openmed/pull/1620) Add Nigeria NIN and BVN recognizers with +234 mobile prefix validation and deterministic surrogates (1 audited commit)
  - `6905448c456a` feat: add Nigerian NIN and BVN recognition (#1620)
- [#1621](https://github.com/maziyarpanahi/openmed/pull/1621) Add Ghana Card and Kenya identity recognizers (1 audited commit)
  - `2e3029f93007` feat: add Ghana and Kenya identity recognizers (#1621)
- [#1623](https://github.com/maziyarpanahi/openmed/pull/1623) Add Swahili language pack with Sheng clinical note handling (1 audited commit)
  - `d53bd2f14dca` feat: add Swahili PII language pack (#1623)
- [#1625](https://github.com/maziyarpanahi/openmed/pull/1625) Add isiZulu and isiXhosa PII packs with South African ID validation (1 audited commit)
  - `c0b097b37020` feat: add isiZulu and isiXhosa PII packs (#1625)
- [#1626](https://github.com/maziyarpanahi/openmed/pull/1626) Add MasakhaNER African-language NER evaluation suite (1 audited commit)
  - `12a7d05c8aaf` feat: add MasakhaNER evaluation suite (#1626)
- [#1627](https://github.com/maziyarpanahi/openmed/pull/1627) Add South Africa POPIA policy profile (1 audited commit)
  - `e9118835e31f` feat: add South Africa POPIA policy profile (#1627)
- [#1628](https://github.com/maziyarpanahi/openmed/pull/1628) Add Nigeria NDPA 2023 policy profile (1 audited commit)
  - `cb7078075c05` feat: add Nigeria NDPA policy profile (#1628)
- [#1629](https://github.com/maziyarpanahi/openmed/pull/1629) Add Kenya Data Protection Act 2019 policy profile (ke_dpa) with health-data handling posture (1 audited commit)
  - `d4aac730334d` feat: add Kenya DPA policy profile (#1629)
- [#1631](https://github.com/maziyarpanahi/openmed/pull/1631) feat: add de-identified DHIS2 district exporter (1 audited commit)
  - `1b05eb865b21` feat: add privacy-safe DHIS2 exporter (#1631)
- [#1849](https://github.com/maziyarpanahi/openmed/pull/1849) feat(clinical): radiology report section parser with stated RADS capture (4 audited commits)
  - `f325d28b7d54` feat(clinical): add radiology report section parser with stated RADS capture
  - `f6810cd6e6ff` fix(clinical): harden radiology report parsing
  - `3fafae7ba562` fix: keep radiology changelog mergeable
  - `e4d57be15d82` Merge pull request #1849 from PouyanJay/feat/radiology-report-parser
- [#1632](https://github.com/maziyarpanahi/openmed/pull/1632) Add resilient integrity-checked model downloads (1 audited commit)
  - `eaadb395a24f` feat: add resilient integrity-checked model downloads (#1632)
- [#1852](https://github.com/maziyarpanahi/openmed/pull/1852) feat: add Urdu RTL PII language pack with Pakistani CNIC validation (6 audited commits)
  - `b4b30fe68ab9` feat: Add an Urdu (ur) RTL PII language pack with Pakistani CNIC validator
  - `cb0f276f6eaf` Merge branch 'master' into urdu_lang_pack
  - `c09ede04e1fc` Merge remote-tracking branch 'origin/master' into urdu_lang_pack
  - `1013c62da2f5` fix: complete Urdu CNIC language pack
  - `a6ae3df40b17` Merge remote-tracking branch 'origin/master' into urdu_lang_pack
  - `f9cead16b1f7` Merge pull request #1852 from AlyanPremani05/urdu_lang_pack
- [#1634](https://github.com/maziyarpanahi/openmed/pull/1634) Add CPU-only low-resource de-identification profile (1 audited commit)
  - `3d4273e604fb` feat: add CPU-only low-resource de-identification profile (#1634)
- [#1635](https://github.com/maziyarpanahi/openmed/pull/1635) Add crash-safe batch checkpoints and resume (1 audited commit)
  - `449ce08f97bf` feat: add crash-safe batch checkpoints and resume (#1635)
- [#1562](https://github.com/maziyarpanahi/openmed/pull/1562) Add Chinese clinical NER evaluation foundation (1 audited commit)
  - `e2658f963362` feat: add Chinese clinical NER evaluation foundation (#1562)
- [#1567](https://github.com/maziyarpanahi/openmed/pull/1567) Add Indic grapheme-safe span offsets (1 audited commit)
  - `05adab7cce8c` feat: add Indic grapheme-safe span offsets (#1567)
- [#1574](https://github.com/maziyarpanahi/openmed/pull/1574) Aadhaar recognizer hardening: Verhoeff validation, UIDAI masking rules, and checksum-valid surrogates (1 audited commit)
  - `f19754a1d37b` feat: harden Aadhaar de-identification (#1574)
- [#1581](https://github.com/maziyarpanahi/openmed/pull/1581) Add synthetic India code-mixed clinical de-identification corpus (1 audited commit)
  - `8bc252ad8e79` feat: add synthetic India clinical de-identification corpus (#1581)
- [#1589](https://github.com/maziyarpanahi/openmed/pull/1589) feat: add Chinese and Indic optional extras (1 audited commit)
  - `d6ecd85bf22e` feat: add Chinese and Indic optional extras (#1589)
- [#1590](https://github.com/maziyarpanahi/openmed/pull/1590) Audit PII tokenizer script coverage (1 audited commit)
  - `7268d6ac9939` feat: audit PII tokenizer script coverage (#1590)
- [#1591](https://github.com/maziyarpanahi/openmed/pull/1591) Verify cached model artifacts and signed manifests (1 audited commit)
  - `e0896dfe83c1` feat: verify cached model integrity (#1591)
- [#1619](https://github.com/maziyarpanahi/openmed/pull/1619) Add South African ID and mobile phone recognizers (1 audited commit)
  - `29c4398aa34b` feat: add South African ID and mobile phone recognizers (#1619)
- [#1622](https://github.com/maziyarpanahi/openmed/pull/1622) Add Egypt and Morocco identity recognizers (1 audited commit)
  - `d23616b474ad` feat: add Egypt and Morocco identity recognizers (#1622)
- [#1624](https://github.com/maziyarpanahi/openmed/pull/1624) Amharic language pack with Ethiopic script detection and grapheme-safe offsets (1 audited commit)
  - `bedef9103ff4` feat: add Amharic PII language pack (#1624)
- [#1630](https://github.com/maziyarpanahi/openmed/pull/1630) OpenMRS adapter: de-identify REST and FHIR2 handoffs locally (1 audited commit)
  - `675c2114fb67` feat: add local-first OpenMRS handoff adapter (#1630)
- [#1633](https://github.com/maziyarpanahi/openmed/pull/1633) Add offline installation kit builder (1 audited commit)
  - `37c9cd07f94c` feat: add air-gapped install kit builder (#1633)
- [#1841](https://github.com/maziyarpanahi/openmed/pull/1841) feat: add SMS short-text de-identification (1 audited commit)
  - `02eca8dde552` feat: add SMS short-text de-identification (#1841)
- [#1636](https://github.com/maziyarpanahi/openmed/pull/1636) Add clinical abbreviation and acronym sense disambiguation (1 audited commit)
  - `7796a8a405e9` feat: add clinical abbreviation and acronym sense disambiguation (#1636)
- [#1637](https://github.com/maziyarpanahi/openmed/pull/1637) Build a shared free-vocabulary lexical matcher engine and loader registry (1 audited commit)
  - `ffccf9559daa` feat: add shared free-vocabulary lexical matcher (#1637)
- [#1638](https://github.com/maziyarpanahi/openmed/pull/1638) Add tamper-evident audit chains for de-identification runs (1 audited commit)
  - `70e800c3a8a2` feat: add tamper-evident audit chains (#1638)
- [#1639](https://github.com/maziyarpanahi/openmed/pull/1639) Add a HIPAA Safe Harbor attestation report generator (1 audited commit)
  - `95376dc58e22` Add a HIPAA Safe Harbor attestation report generator (#1639)
- [#1640](https://github.com/maziyarpanahi/openmed/pull/1640) Add clinical coreference resolution linking entity mentions and pronouns (1 audited commit)
  - `49d3f56b657c` Add clinical coreference resolution linking entity mentions and pronouns (#1640)
- [#1641](https://github.com/maziyarpanahi/openmed/pull/1641) Normalize TIMEX3 temporal expressions to ISO values (1 audited commit)
  - `aecb78218c99` Normalize TIMEX3 temporal expressions to ISO values (#1641)
- [#1642](https://github.com/maziyarpanahi/openmed/pull/1642) Render a public auto-published benchmark leaderboard from archived eval reports (1 audited commit)
  - `16330e94924f` Render a public benchmark leaderboard from archived eval reports (#1642)
- [#1643](https://github.com/maziyarpanahi/openmed/pull/1643) Add a k-anonymity engine for tabular outputs (1 audited commit)
  - `65471ff0ffe8` Add a k-anonymity engine for tabular outputs (#1643)
- [#1644](https://github.com/maziyarpanahi/openmed/pull/1644) Add an eval-result provenance and reproducibility-hash ledger (1 audited commit)
  - `e5904a0969c3` Add an eval-result provenance and reproducibility-hash ledger (#1644)
- [#1647](https://github.com/maziyarpanahi/openmed/pull/1647) Add Chinese sentence segmentation honoring CJK punctuation (1 audited commit)
  - `6436a26e70cd` Add Chinese sentence segmentation honoring CJK punctuation (#1647)
- [#1648](https://github.com/maziyarpanahi/openmed/pull/1648) Add Chinese terminology grounding for user-supplied dictionaries (1 audited commit)
  - `de26a4cfc4b1` feat: add Chinese terminology grounding (#1648)
- [#1649](https://github.com/maziyarpanahi/openmed/pull/1649) Chinese address de-identification across province/city/district hierarchy with consistent surrogates (1 audited commit)
  - `cd8d5160e030` feat: add Chinese hierarchical address de-identification (#1649)
- [#1650](https://github.com/maziyarpanahi/openmed/pull/1650) Add Chinese mobile, bank-card, and travel-document recognizers (1 audited commit)
  - `5c854800f003` feat: add Chinese identifier recognizers (#1650)
- [#1651](https://github.com/maziyarpanahi/openmed/pull/1651) Add cross-script Indic transliteration with ISO 15919 (1 audited commit)
  - `8a7a68853a77` feat: add cross-script Indic transliteration (#1651)
- [#1652](https://github.com/maziyarpanahi/openmed/pull/1652) Add Indic danda-aware sentence and word tokenization (1 audited commit)
  - `675766269ee1` feat: add Indic sentence and word tokenization (#1652)
- [#1656](https://github.com/maziyarpanahi/openmed/pull/1656) Add optional Indic NER and 11-language evaluation (1 audited commit)
  - `779fdf684d0d` feat: add optional Indic NER evaluation (#1656)
- [#1658](https://github.com/maziyarpanahi/openmed/pull/1658) Add code-mixed Hinglish de-identification pipeline (1 audited commit)
  - `2cced3bab6a2` feat: add code-mixed Hinglish de-identification (#1658)
- [#1660](https://github.com/maziyarpanahi/openmed/pull/1660) feat: add India health-ID de-identification mode (1 audited commit)
  - `e1c8404aaf0f` feat: add India health-ID de-identification mode (#1660)
- [#1661](https://github.com/maziyarpanahi/openmed/pull/1661) Add India code-mixed clinical NER (1 audited commit)
  - `4e15672fffb1` feat: add India code-mixed clinical NER (#1661)
- [#1662](https://github.com/maziyarpanahi/openmed/pull/1662) India AYUSH and Indian drug terminology grounding (user-supplied, license-aware) (1 audited commit)
  - `0f6c2313b604` feat: add license-aware India terminology grounding (#1662)
- [#1663](https://github.com/maziyarpanahi/openmed/pull/1663) India locale-correct surrogate providers (1 audited commit)
  - `7e5132501661` feat: add India locale surrogate providers (#1663)
- [#1664](https://github.com/maziyarpanahi/openmed/pull/1664) Add consistent India transliterated-name surrogates (1 audited commit)
  - `60ab34c39cad` feat: add consistent India transliterated-name surrogates (#1664)
- [#1666](https://github.com/maziyarpanahi/openmed/pull/1666) Add license-aware CMeEE and Naamapadam eval suites (1 audited commit)
  - `adf50eefe325` feat: add license-aware CMeEE and Naamapadam eval suites (#1666)
- [#1667](https://github.com/maziyarpanahi/openmed/pull/1667) Multilingual surrogate framework with script-correct providers and cross-document consistency (1 audited commit)
  - `c2781792b683` feat: add script-correct multilingual surrogates (#1667)
- [#1668](https://github.com/maziyarpanahi/openmed/pull/1668) Package compact on-device segmenters for MLX, CoreML, and ONNX (1 audited commit)
  - `be19eada6064` feat: package compact on-device segmenters (#1668)
- [#1670](https://github.com/maziyarpanahi/openmed/pull/1670) Bring Simplified Chinese README to full parity and add translation drift check in CI (1 audited commit)
  - `d73cec9979b1` docs: enforce Chinese README parity (#1670)
- [#1671](https://github.com/maziyarpanahi/openmed/pull/1671) Bring Hindi README to parity with a synthetic Hinglish example (1 audited commit)
  - `5f117a09cfe5` docs: bring Hindi README to parity (#1671)
- [#1673](https://github.com/maziyarpanahi/openmed/pull/1673) docs: add China mirror and offline-cache onboarding (1 audited commit)
  - `f2135575ff80` docs: add China mirror and offline-cache onboarding (#1673)
- [#1674](https://github.com/maziyarpanahi/openmed/pull/1674) docs: add India DPDP onboarding guide (1 audited commit)
  - `7eb132d82053` docs: add India DPDP onboarding guide (#1674)
- [#1675](https://github.com/maziyarpanahi/openmed/pull/1675) Add Chinese and Hindi de-identification examples (1 audited commit)
  - `b9dcce966a3c` feat: add Chinese and Hindi de-identification examples (#1675)
- [#1676](https://github.com/maziyarpanahi/openmed/pull/1676) Add multilingual de-identification Space demo (1 audited commit)
  - `9351049ab9ec` feat: add multilingual de-identification Space demo (#1676)
- [#1678](https://github.com/maziyarpanahi/openmed/pull/1678) Add API-surface migration completeness gate (1 audited commit)
  - `dd9d40a5dd40` Add API-surface migration completeness gate (#1678)
- [#1679](https://github.com/maziyarpanahi/openmed/pull/1679) Add East African national ID recognizers (1 audited commit)
  - `4410103f5320` Add East African national ID recognizers (#1679)
- [#1680](https://github.com/maziyarpanahi/openmed/pull/1680) Add pan-African mobile phone patterns and prefix-preserving surrogates (1 audited commit)
  - `ce304e269592` Add pan-African mobile phone patterns and prefix-preserving surrogates (#1680)
- [#1681](https://github.com/maziyarpanahi/openmed/pull/1681) Add M-Pesa transaction code protection for Kenya and Tanzania (1 audited commit)
  - `9a31ba3399f2` Add M-Pesa transaction code protection for Kenya and Tanzania (#1681)
- [#1683](https://github.com/maziyarpanahi/openmed/pull/1683) Add mobile-money billing reference recognizers (1 audited commit)
  - `cf1fc8371f3d` feat: recognize mobile-money billing identifiers (#1683)
- [#1684](https://github.com/maziyarpanahi/openmed/pull/1684) Add Kenya KMHFL and Nigeria HFR health-facility code support (1 audited commit)
  - `a5350ff8a2da` feat: add African health facility code support (#1684)
- [#1685](https://github.com/maziyarpanahi/openmed/pull/1685) Add Hausa Boko and Ajami PII pack (1 audited commit)
  - `64758633f9fc` feat: add Hausa Boko and Ajami PII pack (#1685)
- [#1855](https://github.com/maziyarpanahi/openmed/pull/1855) Add deterministic radiology finding extractor (4 audited commits)
  - `3c67a01573c1` Add deterministic radiology finding extractor
  - `ea240d9e5dd0` Merge remote-tracking branch 'origin/master' into pr-1855
  - `0ffb352c081d` fix: complete radiology finding extraction
  - `241ed36bff90` Merge pull request #1855 from Udaytaneja/feature/radiology-finding-extractor
- [#1686](https://github.com/maziyarpanahi/openmed/pull/1686) Yoruba language pack with combining-diacritic-safe span offsets (1 audited commit)
  - `b1541bd11e30` feat: add Yoruba PII pack with grapheme-safe offsets (#1686)
- [#1687](https://github.com/maziyarpanahi/openmed/pull/1687) Add Igbo language pack for Nigerian clinical text (1 audited commit)
  - `78e45e6cc674` feat: add Igbo PII language pack (#1687)
- [#1688](https://github.com/maziyarpanahi/openmed/pull/1688) African French and Portuguese locale surrogate providers (1 audited commit)
  - `bde6c377fcf9` feat: add African French and Portuguese locale surrogates (#1688)
- [#1689](https://github.com/maziyarpanahi/openmed/pull/1689) Add Egypt PDPL and Morocco Law 09-08 profiles (1 audited commit)
  - `5cff74175c39` feat: add Egypt and Morocco privacy profiles (#1689)
- [#1690](https://github.com/maziyarpanahi/openmed/pull/1690) Add Africa data-residency deployment guide and attestation reports (1 audited commit)
  - `49bf7a4f2d63` feat: add Africa data-residency attestations (#1690)
- [#1691](https://github.com/maziyarpanahi/openmed/pull/1691) Add African healthcare-context safety-sweep terms (1 audited commit)
  - `2e8ecd28486e` feat: add African context safety-sweep terms (#1691)
- [#1692](https://github.com/maziyarpanahi/openmed/pull/1692) OpenHIE mediator packaging: run the de-identification service as an OpenHIM mediator (1 audited commit)
  - `bcc9d19c62fb` feat: add OpenHIM mediator packaging (#1692)
- [#1694](https://github.com/maziyarpanahi/openmed/pull/1694) feat: de-identify community health worker form exports (1 audited commit)
  - `b06833981cdf` feat: de-identify CHW form exports (#1694)
- [#1695](https://github.com/maziyarpanahi/openmed/pull/1695) feat: add WHO SMART Guidelines FHIR profile checks (1 audited commit)
  - `6e41f435b015` feat: check SMART FHIR profile conformance (#1695)
- [#1696](https://github.com/maziyarpanahi/openmed/pull/1696) Add model size budget command (1 audited commit)
  - `d0a8e7d5a524` feat: add model size budget command (#1696)
- [#1701](https://github.com/maziyarpanahi/openmed/pull/1701) Add Swahili README and African developer onboarding (1 audited commit)
  - `73fa605ba9c8` Add Swahili README and African developer onboarding (#1701)
- [#1703](https://github.com/maziyarpanahi/openmed/pull/1703) Add ARM SMS latency benchmark and budget gate (1 audited commit)
  - `f0c6f1f925f0` Add ARM SMS latency benchmark and budget gate (#1703)
- [#1645](https://github.com/maziyarpanahi/openmed/pull/1645) Add Simplified/Traditional Chinese conversion with offset-preserving alignment (1 audited commit)
  - `348014388991` Add Simplified/Traditional Chinese conversion with offset-preserving alignment (#1645)
- [#1646](https://github.com/maziyarpanahi/openmed/pull/1646) Add Chinese numeral normalization for dates, IDs, and quantities (1 audited commit)
  - `b2de38e0a720` Add Chinese numeral normalization for dates, IDs, and quantities (#1646)
- [#1657](https://github.com/maziyarpanahi/openmed/pull/1657) Add token-level Hinglish language routing for de-identification (1 audited commit)
  - `891d01c61c8d` Add token-level Hinglish language routing for de-identification (#1657)
- [#1659](https://github.com/maziyarpanahi/openmed/pull/1659) Add Indian multi-identifier recognizer pack (1 audited commit)
  - `1e4258d61211` Add Indian multi-identifier recognizer pack (#1659)
- [#1672](https://github.com/maziyarpanahi/openmed/pull/1672) docs: add Chinese and Hindi site locales (1 audited commit)
  - `81bbc7e7c1f5` docs: add Chinese and Hindi site locales (#1672)
- [#1677](https://github.com/maziyarpanahi/openmed/pull/1677) Harden multilingual ingestion boundaries (1 audited commit)
  - `898073dc2372` Harden multilingual ingestion boundaries (#1677)
- [#1693](https://github.com/maziyarpanahi/openmed/pull/1693) Add offline ICD-11 MMS snapshot grounding (1 audited commit)
  - `a8a5d5057bdf` Add offline ICD-11 MMS snapshot grounding (#1693)
- [#1699](https://github.com/maziyarpanahi/openmed/pull/1699) Add mirror and proxy installation guidance (1 audited commit)
  - `886184d5c6ca` Add mirror and proxy installation guidance (#1699)
- [#1842](https://github.com/maziyarpanahi/openmed/pull/1842) Build an adversarial-PHI red-team corpus and harness for the redactor (1 audited commit)
  - `6927964116e9` Build an adversarial-PHI red-team corpus and harness for the redactor (#1842)
- [#1858](https://github.com/maziyarpanahi/openmed/pull/1858) Fix PharmaDetect entity boundaries and medication filtering (1 audited commit)
  - `aab326d9c2c8` fix: improve PharmaDetect entity precision (#1858)
- [#1704](https://github.com/maziyarpanahi/openmed/pull/1704) Add Nordic PII language packs (Swedish, Danish, Norwegian) (1 audited commit)
  - `8d4af5c5315c` feat: add Nordic PII language packs (#1704)
- [#1705](https://github.com/maziyarpanahi/openmed/pull/1705) Add GDPR and EU AI Act compliance templates (1 audited commit)
  - `e32661ec8a8f` docs: add GDPR and EU AI Act templates (#1705)
- [#1707](https://github.com/maziyarpanahi/openmed/pull/1707) Add LlamaIndex node redaction postprocessor (1 audited commit)
  - `fb5bed7d6c92` feat: add node redaction postprocessor (#1707)
- [#1708](https://github.com/maziyarpanahi/openmed/pull/1708) Add a WASM/WebGPU browser inference demo and load-time benchmark page (1 audited commit)
  - `f69a51a49895` feat: add browser PII benchmark demo (#1708)
- [#1752](https://github.com/maziyarpanahi/openmed/pull/1752) Add a synthetic gold-corpus annotation toolkit with BRAT and CoNLL IO (1 audited commit)
  - `28e8f3f790a7` feat: add gold-corpus annotation toolkit (#1752)
- [#1753](https://github.com/maziyarpanahi/openmed/pull/1753) Add ISO 27701/27001 control-evidence pack generator (1 audited commit)
  - `64b9fa8d6119` feat: add ISO control evidence pack generator (#1753)
- [#1754](https://github.com/maziyarpanahi/openmed/pull/1754) Add consent and data-use tag enforcement (1 audited commit)
  - `bf9404852e41` feat: enforce consent data-use tags (#1754)
- [#1756](https://github.com/maziyarpanahi/openmed/pull/1756) Add an AWQ grounding embedder recall gate (1 audited commit)
  - `b789714781b4` feat: add AWQ grounding recall gate (#1756)
- [#1757](https://github.com/maziyarpanahi/openmed/pull/1757) Add a per-language leakage dashboard renderer over benchmark runs (1 audited commit)
  - `c1129ee870b1` Add a per-language leakage dashboard renderer over benchmark runs (#1757)
- [#1759](https://github.com/maziyarpanahi/openmed/pull/1759) Add a discharge-summary section structurer with typed slots (1 audited commit)
  - `1e88f6d0b970` feat: add discharge-summary section structurer (#1759)
- [#1760](https://github.com/maziyarpanahi/openmed/pull/1760) Add a synthetic tabular-data generator preserving column distributions (1 audited commit)
  - `80f98267fa4e` Add a synthetic tabular-data generator preserving column distributions (#1760)
- [#1763](https://github.com/maziyarpanahi/openmed/pull/1763) Add ISCII and legacy-font Devanagari conversion (1 audited commit)
  - `0904af6004f4` Add ISCII and legacy-font Devanagari conversion (#1763)
- [#1764](https://github.com/maziyarpanahi/openmed/pull/1764) Add conservative Indic morphology boundary refinement (1 audited commit)
  - `b943ee163335` Add conservative Indic morphology boundary refinement (#1764)
- [#1765](https://github.com/maziyarpanahi/openmed/pull/1765) Add transliteration-robust Indian name matching (1 audited commit)
  - `3898026e8fec` Add transliteration-robust Indian name matching (#1765)
- [#1860](https://github.com/maziyarpanahi/openmed/pull/1860) feat: Added Russian (ru) PII language package (5 audited commits)
  - `b82d51db0c9d` Added ru PII package
  - `763a673591b2` Updated CHANGELOG
  - `24e5f9b33ae1` Merge remote-tracking branch 'origin/master' into review/pr-1860
  - `0ba6ddac192f` fix: complete Russian PII language pack
  - `37937a07dbb6` Merge pull request #1860 from mrfeathers/featire/om-293-ru-pii-language
- [#1766](https://github.com/maziyarpanahi/openmed/pull/1766) Add optional MuRIL and IndicBERT encoder backbones (1 audited commit)
  - `f00b739a0efb` Add optional MuRIL and IndicBERT encoder backbones (#1766)
- [#1857](https://github.com/maziyarpanahi/openmed/pull/1857) feat: add scrubadub adapter to openmed.interop (5 audited commits)
  - `f43157e68795` feat: add scrubadub adapter to openmed.interop
  - `d148ce9d036d` Merge remote-tracking branch 'origin/master' into review/pr-1857
  - `27a083bc854e` fix: complete scrubadub adapter integration
  - `8ef1ebf7aa07` Merge remote-tracking branch 'origin/master' into review/pr-1857
  - `bc61cc6bbf4b` Merge pull request #1857 from affanhamid/feat/scrubadub-interop-adapter
- [#1859](https://github.com/maziyarpanahi/openmed/pull/1859) feat(eval): add release-readiness gate aggregating shippability checks (#1814) (6 audited commits)
  - `f08924a8d354` feat(eval): add release-readiness gate aggregating shippability checks (#1814)
  - `4811144c251f` Merge remote-tracking branch 'origin/master' into review/pr-1859
  - `077edcc33e11` fix: complete release readiness gate
  - `e7d7fab39f14` Merge remote-tracking branch 'origin/master' into review/pr-1859
  - `dfac7315bdb8` fix: use POSIX path separators in _display_path for cross-platform CI
  - `6a6f33808723` Merge pull request #1859 from JonthanaHanh/feat/release-readiness-gate-1814-v2
- [#1706](https://github.com/maziyarpanahi/openmed/pull/1706) Add scispaCy/QuickUMLS approximate-linker adapters (1 audited commit)
  - `8c0adbaaade3` feat: add UMLS linker adapters (#1706)
- [#1751](https://github.com/maziyarpanahi/openmed/pull/1751) Add a model-sharding and streaming weight loader for low-RAM devices (1 audited commit)
  - `98c032dad909` Add a model-sharding and streaming weight loader for low-RAM devices (#1751)
- [#1846](https://github.com/maziyarpanahi/openmed/pull/1846) Add coverage-guided fuzzing for document format parsers (1 audited commit)
  - `cfbcdc7a7e96` Add coverage-guided fuzzing for document format parsers (#1846)
- [#1758](https://github.com/maziyarpanahi/openmed/pull/1758) Add regression escape tracker dashboard (1 audited commit)
  - `9fb493e99483` Add regression escape tracker dashboard (#1758)
- [#1847](https://github.com/maziyarpanahi/openmed/pull/1847) Add multilingual clinical relation extraction (1 audited commit)
  - `6aa5df6b3cc3` feat: add multilingual relation extraction (#1847)
- [#1767](https://github.com/maziyarpanahi/openmed/pull/1767) Add Central and Eastern European PII language packs (1 audited commit)
  - `0189805b8145` feat: add Central and Eastern European PII packs (#1767)
- [#1768](https://github.com/maziyarpanahi/openmed/pull/1768) Add GGUF embedding-backbone export for grounding retrieval (1 audited commit)
  - `a1b21b3d7631` feat: add GGUF embedding backbone export (#1768)
- [#1769](https://github.com/maziyarpanahi/openmed/pull/1769) Add a Nix flake for reproducible builds and dev shells (1 audited commit)
  - `1adc8abdda22` Add a Nix flake for reproducible builds and dev shells (#1769)
- [#1777](https://github.com/maziyarpanahi/openmed/pull/1777) feat: add watchOS and visionOS OpenMedKit targets (1 audited commit)
  - `0d4b5f6081ff` feat: add watchOS and visionOS OpenMedKit targets (#1777)
- [#1865](https://github.com/maziyarpanahi/openmed/pull/1865) Build exact Chinese character-to-word offset mapping (1 audited commit)
  - `ad9c1b987026` feat: add Chinese character-word offset mapping (#1865)
- [#1854](https://github.com/maziyarpanahi/openmed/pull/1854) feat(clinical): add serial measurement and trend extractor (4 audited commits)
  - `ff25ee23685e` feat(clinical): add serial measurement and trend extractor
  - `cb133e1d07ca` Merge remote-tracking branch 'origin/master' into HEAD
  - `51698d4ff879` fix: complete measurement trend API and provenance
  - `a51e666086db` Merge pull request #1854 from PouyanJay/feat/serial-measurement-trend
- [#1885](https://github.com/maziyarpanahi/openmed/pull/1885) feat: add procedures zero-shot domain and DEVICE canonical label (4 audited commits)
  - `172e4b237e36` feat: add procedures zero-shot domain and DEVICE canonical label
  - `bfd493cc5235` fix: align clinical equipment with device taxonomy
  - `c6a26b8fd7f7` Merge remote-tracking branch 'origin/master' into HEAD
  - `f0266be4b69b` Merge pull request #1885 from RonitGandhi/fix/issue-313
- [#1892](https://github.com/maziyarpanahi/openmed/pull/1892) feat: add PySpark pandas_udf for batch de-identification (6 audited commits)
  - `e626cb6e39cf` feat: add PySpark pandas_udf for batch de-identification
  - `767fb47fd33e` fix: complete Spark UDF runtime extra
  - `9cbda1aee40a` fix: update GitPython past vulnerable releases
  - `3f3a245f596c` Merge remote-tracking branch 'origin/master' into HEAD
  - `d54d6758890e` Merge remote-tracking branch 'origin/master' into HEAD
  - `3e4f67b74615` Merge pull request #1892 from affanhamid/feat/spark-deidentify-udf
- [#1893](https://github.com/maziyarpanahi/openmed/pull/1893) Document ONNX and WebGPU export (2 audited commits)
  - `eb6ed0341a9c` Document ONNX and WebGPU export
  - `47d626010764` Merge pull request #1893 from alberthammerich/docs-onnx-webgpu-export
- [#1869](https://github.com/maziyarpanahi/openmed/pull/1869) Add grapheme-safe scalar span parity for Swift de-identification (1 audited commit)
  - `e21db5e29484` feat: add grapheme-safe scalar span parity (#1869)
- [#1873](https://github.com/maziyarpanahi/openmed/pull/1873) Add Marathi PII language pack (1 audited commit)
  - `2f6dcee26a93` feat: add Marathi PII language pack (#1873)
- [#1888](https://github.com/maziyarpanahi/openmed/pull/1888) Add a consumer agent-usage guide and ready-to-use repository skills (1 audited commit)
  - `b266684cf72d` feat: add agent usage guide and repository skills (#1888)
- [#1889](https://github.com/maziyarpanahi/openmed/pull/1889) Add Afrikaans PII language pack via Dutch pattern transfer (1 audited commit)
  - `86f3427a9f26` feat: add Afrikaans PII language pack (#1889)
- [#1867](https://github.com/maziyarpanahi/openmed/pull/1867) Add CJK-aware span decoding for Chinese text (1 audited commit)
  - `3cd0f0fb3a62` Add CJK-aware span decoding for Chinese text (#1867)
- [#1872](https://github.com/maziyarpanahi/openmed/pull/1872) Add Tamil PII language pack with native surrogates (1 audited commit)
  - `a5d42d46f5a0` Add Tamil PII language pack with native surrogates (#1872)
- [#1879](https://github.com/maziyarpanahi/openmed/pull/1879) Add path-filtered CJK and Indic fixture CI job (1 audited commit)
  - `92a85f1d3a3a` Add path-filtered CJK and Indic fixture CI job (#1879)
- [#1880](https://github.com/maziyarpanahi/openmed/pull/1880) Add Chinese and Indic throughput release gates (1 audited commit)
  - `79219f203ba8` Add Chinese and Indic throughput release gates (#1880)
- [#1882](https://github.com/maziyarpanahi/openmed/pull/1882) Publish Chinese and Indic PII registry metadata and model cards (1 audited commit)
  - `1220bf3dee02` Publish Chinese and Indic PII registry metadata and model cards (#1882)
- [#1887](https://github.com/maziyarpanahi/openmed/pull/1887) Ship an MCP-enabled container image and compose service (1 audited commit)
  - `c9aa1f5c784e` feat: add MCP container service (#1887)
- [#1890](https://github.com/maziyarpanahi/openmed/pull/1890) Add pan-African Malabo baseline and policy coverage eval (1 audited commit)
  - `90035ff6215a` Add pan-African Malabo baseline and policy coverage eval (#1890)
- [#1891](https://github.com/maziyarpanahi/openmed/pull/1891) African deployment reference: facility EMR to national HMIS synthetic demo (1 audited commit)
  - `8c5cf78ff975` feat: add African OpenMRS to DHIS2 reference (#1891)
- [#1883](https://github.com/maziyarpanahi/openmed/pull/1883) Add Pinyin romanization and deterministic Chinese name surrogates (1 audited commit)
  - `3e16ae7f2f24` Add Pinyin romanization and deterministic Chinese name surrogates (#1883)
- [#1884](https://github.com/maziyarpanahi/openmed/pull/1884) Add an Odia (or) PII language pack with native or_IN surrogates and Bengali-script confusion guards (1 audited commit)
  - `936fdd8dc3cf` feat: add Odia PII language pack (#1884)
- [#1886](https://github.com/maziyarpanahi/openmed/pull/1886) Add Assamese PII language pack with Bengali-script disambiguation (1 audited commit)
  - `04e0fd4c6e5d` feat: add Assamese PII language pack (#1886)
- [#1894](https://github.com/maziyarpanahi/openmed/pull/1894) feat(clinical): add longitudinal document near-duplicate hash and cop… (5 audited commits)
  - `c110ef63f4f0` feat(clinical): add longitudinal document near-duplicate hash and copy-forward linker
  - `abc2c93d52e1` fix: complete document linking provenance and safety
  - `75b8ef2f6ad3` Merge remote-tracking branch 'origin/master' into HEAD
  - `7f64df515df6` Merge remote-tracking branch 'origin/master' into HEAD
  - `f66f4f155c3a` Merge pull request #1894 from eslam-ahmed43/feat/document-linking-om-834
- [#1866](https://github.com/maziyarpanahi/openmed/pull/1866) docs: one-command multi-agent install and quickstart for the skills catalog (5 audited commits)
  - `023b206f8ad0` docs: one-command multi-agent install and quickstart for the skills catalog
  - `e44cd9aef37f` Merge remote-tracking branch 'origin/master' into feature/skills-multi-agent-readme
  - `f2010191d2ff` fix: harden multi-agent skills onboarding
  - `dfa492bfe183` test: make skills installer checks portable
  - `7d592dd86b3f` Merge pull request #1866 from maziyarpanahi/feature/skills-multi-agent-readme
- [#1900](https://github.com/maziyarpanahi/openmed/pull/1900) Render the MCP server from the tool registry with annotations and structured output (2 audited commits)
  - `ea654a7a24d0` feat: add structured registry tool metadata
  - `5c005e3c5aff` Merge pull request #1900 from maziyarpanahi/feature/om-394-mcp-server-registry-annotations-structured-outpu

</details>

<details>
<summary>Direct, integration, and release-preparation commits</summary>

- `364c4f3b116d` fix: preserve multi-arch release images
- `410da369ac43` Update README.md
- `70140723c86c` chore: set package version to 2.0.0
- `ada930a1642e` fix: harden v2 package build inputs
- `cb961e2644eb` chore: refresh the v2 dependency lock
- `17b42800aa2c` test: guard root-anchored package inputs
- `972573949933` fix: allow explicit models for pattern-only languages
- `58a4200b365e` test: cover explicit Afrikaans model routing
- `f5de56f4958f` fix: resolve spaCy factory annotations eagerly
- `9af355db3686` ci: align v2 release gates with v1.9.1
- `433868420bf4` docs: record the OpenMed 2.0.0 release
- `d0c057c54a92` docs: add the 1.9 to 2.0 migration guide
- `0fc824d4d175` docs: add OpenMed 2.0.0 release notes
- `765cf1cd820f` docs: add v2 release pages to navigation
- `e607c7618469` docs: make 2.0.0 the current documentation release
- `c65be2e2ff46` docs: update the Hindi landing page for v2
- `f4e7653be094` docs: update the Chinese landing page for v2
- `98e717b44e1b` docs: link v2 compatibility guidance from the feature map
- `92f81d23059f` docs: finalize the v2 migration contract
- `c57e34475a5f` docs: update example installation for v2
- `a23d7e91bf1e` docs: update REST health output for v2
- `848b309afcd2` docs: update Android quickstart for v2
- `c37a4ae2924d` docs: update Android export coordinates for v2
- `7593d831c158` docs: update OpenMedKit installation for v2
- `0eb3214bd05b` docs: update Helm deployment examples for v2
- `0177ba797889` docs: update provenance verification for v2
- `ef1037838ed8` docs: update the website release metadata to v2
- `5d6b8201d8ff` docs: regenerate the v2 OpenAPI artifact
- `9b4e46829092` docs: refresh the v2 benchmark leaderboard page
- `5c9a2fbead1a` docs: refresh the v2 benchmark leaderboard data
- `21f60ac9c52a` docs: update the main README for v2
- `f2ae630c6b26` docs: update the Arabic Swift release coordinate
- `af4db2d9c5e4` docs: update the German Swift release coordinate
- `3fd66cd8882d` docs: update the Spanish Swift release coordinate
- `b7c88fa21a58` docs: update the Persian Swift release coordinate
- `5cab138f6e75` docs: update the French Swift release coordinate
- `b8fa555db4e0` docs: update the Hindi release coordinates
- `06cf6ced22a6` docs: update the Italian Swift release coordinate
- `d888e107b7f5` docs: update the Japanese Swift release coordinate
- `55e9c5f510ca` docs: update the Dutch Swift release coordinate
- `3109d62e3ec8` docs: update the Portuguese Swift release coordinate
- `3493b3a93918` docs: update the Swahili release coordinates
- `f17acb2cdbb5` docs: update the Telugu Swift release coordinate
- `2b471993c8a5` docs: update the Turkish Swift release coordinate
- `41b09ae8eb26` docs: update the Chinese release coordinates
- `08a5ca4ad2fb` docs: refresh README translation hashes for v2
- `e40cfc5cf156` docs: update Android installation to v2
- `20cc658eb2fd` docs: update the Android library guide for v2
- `7577d55e362c` chore: set the Android library version to 2.0.0
- `eb80e34cbb7f` test: expect the Android 2.0.0 version
- `ac25b508a33b` chore: set the Helm app version to 2.0.0
- `eeb74a94ec4d` chore: set the default Helm image to 2.0.0
- `1dbd4a601883` test: use the v2 image in Helm CI values
- `03a039903df1` test: expect the v2 Helm image
- `c787310511ec` chore: set the web package version to 2.0.0
- `433a03a4ff77` chore: lock the web package at 2.0.0
- `17cae3705305` chore: set the OpenMed demo version to 2.0.0
- `60e04927df1f` chore: set the scan demo version to 2.0.0
- `1967dd381c4b` docs: update the OpenHIM mediator example to v2
- `2375f4c671b5` docs: update the de-identification demo dependency to v2
- `478fec399c06` fix: load converter-marked legacy MLX bundles
- `5c8cbc38f04a` test: cover legacy MLX Hub artifacts
- `ca5b7d3195a1` docs: record legacy MLX compatibility fix
- `252eae93c125` fix: route local privacy-filter artifacts by format
- `be1d3063d841` test: cover local privacy-filter backend routing
- `5dc58c3ae66e` docs: record privacy-filter routing fix
- `a0c1bdf15afc` Add structured quasi-identifier detection
- `e20f01631983` feat: automate structured release risk analysis
- `b3be34286aab` Update CHANGELOG.md
- `d75cfe82b6b9` Update examples.md
- `c5a78fe488cf` Update reidentification-risk.md
- `d3f4bae79571` Create structured_population_risk.py
- `322cc392db19` Update main.py
- `e1219a398b41` Update __init__.py
- `77fdab8eadf4` Create expert_attestation.py
- `6e74ff35eb40` Update expert_review.py
- `0857fea13d74` Update release_evidence.py
- `f32ac2c51608` Update release_gates.py
- `a2ba9755ffdf` Update __init__.py
- `216b6b207eb1` Update dashboard.py
- `1f20972a82fd` Update kanon.py
- `1c81b6460c8b` Create population.py
- `2e32512d8b7c` Update reid.py
- `2d6c4347e1a6` Update release.py
- `404da87e0287` Update qi_detect.py
- `0b08cd9e735a` Update test_risk_release_cli.py
- `e6aa77bca87d` Create test_expert_attestation.py
- `af37d2083b70` Update test_expert_review.py
- `c12b98e804e4` Update test_release_evidence.py
- `64fbaecb5046` Create test_unicode_attribute_names.py
- `da0277fabe57` Update test_audit_report.py
- `5a533ef31a7d` Update test_release_gates.py
- `953bfc97a12b` Create test_direct_identifier_names.py
- `92e124bab1f3` Update test_kanon_enforcement.py
- `c5d1a7af6475` Create test_population_risk.py
- `0e90cf6d2c1e` Update test_release.py
- `e6ed73d4d803` Update test_risk_dashboard.py
- `98b0695758c5` Create test_unicode_column_names.py
- `8756388a7246` Update test_qi_detect.py
- `b6c07862e5a7` Merge branch 'feature/automated-qi-risk-analysis' into release/openmed-200
- `bbfcad9f8467` fix: expose only implemented clinical benchmark tasks
- `cf4f5e914fed` test: cover clinical benchmark task choices
- `288dda9784e8` docs: finalize v2 release notes
- `767612e3cb0b` docs: refresh v2 migration inventory
- `458b7d9fd3c2` docs: synchronize Hindi language coverage
- `679ecb847f75` docs: synchronize website language coverage
- `98c54a5420b5` fix: require secure ONNX dependency routes
- `48eb9bc32b30` chore: refresh the secure dependency lock
- `4359141365d3` docs: record secure optional dependency routes
- `59b18a4b63b3` fix: exclude generated evidence from images
- `063dee8df7fa` test: protect image build contexts
- `f091ef635687` docs: complete the v2 release inventory
- `cd38b4647215` fix: exclude JavaScript dependencies from images
- `7c4e407a9548` test: keep JavaScript dependencies out of images
- `0402798c8713` docs: finalize the v2 release inventory
- `fa4c4ad2a190` test: remove flaky fuzz timing assertions
- `e83dd4766090` docs: record the Windows fuzz fix
- `28d5036c39de` legal: add the ICU license notice
- `271b9c1af457` legal: pin the ICU segmenter provenance
- `8807dace9552` fix: require ICU notices in segmenter bundles
- `cc7637a81a7a` fix: discover the ICU bundle notice
- `5a735b023b2b` fix(swift): validate ICU bundle attribution
- `00a192eb3e25` test(swift): cover the ICU bundle notice
- `f2bd824ec4a8` test: enforce ICU segmenter attribution
- `b8c1970aa88c` test(mlx): require the ICU bundle notice
- `4ef4a2c347de` test(coreml): require the ICU bundle notice
- `591d2cc56990` test(onnx): require the ICU bundle notice
- `c157e00a686b` test(web): require the ICU bundle notice
- `bf092e2605d3` fix: audit bundled license notices
- `333d8e929569` test: guard bundled ICU licensing
- `82d7882d45d7` docs: attribute the bundled ICU rules
- `1162b5009b28` docs: document ICU bundle attribution
- `677eaff81fbc` docs: note the ICU manifest correction
- `6525adb5722c` docs: record ICU attribution hardening

</details>

## [1.9.1] - 2026-07-14

This patch completes the `1.9` distribution rollout without changing the
public inference APIs introduced in `1.9.0`.

### Fixed

- Restored the documented root Swift Package Manager build by processing
  OpenMedKit policy resources in the root package, and moved Swift CI to build
  and test that public package entry point.
- Kept tag-driven Android validation green when the optional Maven Central
  signing credentials are absent while retaining the immutable JitPack release
  path and guarded manual Central uploads.
- Replaced placeholder model repository IDs in runtime and export documentation
  with tested public token-classification and causal-model examples.

### Security

- Updated the locked `setuptools` build dependency to a non-vulnerable release
  so the master and release `pip-audit` gates pass without a waiver.

## [1.9.0] - 2026-07-14

This release adds one model-repository contract for ONNX token-classification
inference across Python, browsers, Node.js, and Android, then extends the
clinical, multilingual privacy, evaluation, documentation, and developer
surfaces delivered after `v1.8.1`.

### Added

- Added concise cross-platform ONNX inference APIs: `OnnxModel` for Python CPU,
  `loadOnnxModel` for WebGPU/WebAssembly, and `OpenMedKit.fromDirectory` for
  Android with Hugging Face tokenizer offset parity. The same exported model
  repository can now serve every supported runtime without application-level
  tokenizer or tensor plumbing (#1550).
- Added a resumable Android ONNX batch rollout runner, Android/ORT model-card
  format metadata, immutable Git-tag installation through JitPack, and runnable
  MLX examples for token classification and GLiNER zero-shot NER (#1550).
- Added the public `openmed` npm package for browser and Node.js inference, with
  synchronized release versions, ESM/CommonJS exports, WebGPU/WebAssembly
  examples, package tests, npm audit enforcement, and provenance-backed tag
  publishing (#1550).
- Added Hugging Face Hub model-pull convenience helpers and artifact-backed
  model-card datasheets generated from provenance-hashed evaluation evidence
  (#1339, #1228).
- Added an offline immunization zero-shot domain with FHIR-aligned display
  labels, canonical policy metadata, synthetic per-label fixtures, and
  exporter-alignment documentation (#1159).
- Added an offline pediatrics-growth zero-shot domain with growth-parameter,
  percentile, z-score, developmental-milestone, feeding-history, and finding
  display labels, canonical policy metadata, and synthetic per-label fixture
  coverage (#1611).
- Added relation metrics, a synthetic gold loader, strict and relaxed clinical
  relation-extraction scoring, an RE release gate, and a dataframe API for
  clinical extraction results (#1211, #1212, #1224).
- Added a Go REST client, a Postman collection, copy-paste REST recipes, and a
  Jupyter/IPython rich display widget for de-identification results (#1379,
  #1385, #1387, #1382).
- Added full Korean (`ko`) and Romanian (`ro`) PII language packs, including
  native identifier validation, locale-aware surrogates, synthetic fixtures,
  and model/service wiring. The model-backed PII allow-list now covers 17
  language codes (#1544, #1389).
- Added Canadian SIN and provincial health-card validators, Australian Medicare
  and TFN validators, CJK family-name-first honorific stripping, RTL-aware
  redacted-output rendering, multilingual clinical section detection,
  translation augmentation for low-resource NER, and multilingual surrogate
  quality gates (#1340, #1342, #1346, #1384, #1226, #1221, #1225).
- Added critical-finding recall and leakage-under-extraction safety gates, a
  multilingual clinical NER benchmark aggregator, a false-negative explorer,
  throughput-versus-accuracy frontier reporting, inference memory profiling,
  property-based de-identification fuzzing, a burned-in-PHI DICOM benchmark,
  and a redactor threat model with leakage-bypass abuse cases (#1213, #1214,
  #1223, #1343, #1347, #1349, #1350, #1388, #1352).
- Added a public-API docstring coverage check plus PEP 561 `py.typed` packaging
  and scoped type-hint coverage for the expanded module surface (#1341, #1348).
- Added persona quickstarts, hardened offline model loading, and a dedicated
  troubleshooting and common-errors guide (#1386, #1380).

### Changed

- Consolidated OpenMed's brand and on-device clinical-AI messaging across the
  repository, documentation, and website (#1415).
- Bounded the ten-stage clinical pipeline on long notes and strengthened offline
  loading paths used by the new runtime quickstarts (#1383, #1386).

### Fixed

- Hardened Android ONNX export and publishing for large external-data graphs,
  Longformer tracing, fp16 metadata, dynamic INT8 graph ordering, optional ORT
  conversion failures, existing Hub repositories, and models that require
  zero-valued `token_type_ids` at runtime (#1550).
- Made Android artifact reuse fail closed when runtime files or ONNX external
  data are missing, required `tokenizer.json` before publication, and kept
  resumable batch cleanup from deleting valid artifacts (#1550).
- Made direct `OpenMed/...-mlx` repository IDs resolve as pre-converted MLX
  artifacts and kept optional tokenizer loading lazy, avoiding unintended
  PyTorch conversion and eager pandas imports (#1550).
- Aligned Python, npm, Swift, Android, Helm, OpenAPI, container, and demo release
  surfaces on `1.9.0` and immutable release coordinates (#1550).

### Security

- Replaced fixable vulnerability waivers with dependency and base-image
  upgrades, and made the vulnerability gate reject waivers when a fixed version
  is available (#1550).
- Added explicit release gates for critical-finding recall and leakage under
  clinical extraction, alongside the redactor threat model, de-identification
  fuzz harness, and synthetic burned-in-PHI DICOM benchmark (#1213, #1214,
  #1350, #1352, #1388).
## [1.8.1] - 2026-07-10

### Fixed

- Fixed automatic PyTorch attention selection so `auto` no longer forces SDPA onto Transformers architectures that do not support it, including `DebertaV2ForTokenClassification`; explicit `eager`, `sdpa`, and `flash_attention_2` selections remain available.
- Changed unavailable accelerated-attention fallbacks to use the architecture-independent eager implementation instead of selecting another accelerated backend from runtime capability alone.

## [1.8.0] - 2026-07-09

This release summarizes the cross-platform runtime, service hardening, multimodal privacy, clinical extraction, and release-evidence work merged after `v1.7.0`. The reviewed range is broad: 434 commits from `v1.7.0` through the final `release/openmed-180` branch tip prepared for the `v1.8.0` tag, covering Android, browser, and React Native runtimes, production service controls, structured health-data pipelines, and the privacy/evaluation gates that keep those surfaces aligned.

### Added

- Added the Android OpenMedKit surface: a Gradle project, Kotlin public API, token-classification decoder, ONNX and ORT Mobile paths, ML Kit OCR adapter, model catalog/download cache, document/image intake, Compose demo, scan demo, Python-to-Android span parity fixtures, Android CI, and guarded Maven Central publishing (#1114, #1115, #1116, #1117, #1118, #1119, #1120, #1121, #1122, #1123, #1124, #1146, #1148, #1149, #1150, #1155, #1156, #1161, #1162).
- Added browser, mobile JavaScript, and cross-platform client runtimes, including a typed OpenMedKit web package for Transformers.js/ONNX Runtime Web, a React Native bridge, Swift-Kotlin parity checks, public API parity coverage, and a typed TypeScript service client surface (#1132, #1177, #1178, #1123).
- Added production service and deployment capabilities: API-key/JWT auth, request correlation IDs, no-PHI JSON logging, OpenTelemetry tracing, gRPC, async jobs and webhooks, Helm deployment, multi-arch containers, circuit breakers, model-load retry/backoff, privacy-gateway redaction before external calls, SMART-on-FHIR bulk ingestion, object-storage batch runs, Spark/Dask/lakehouse/columnar redaction, DuckDB and pandas/polars accessors, agent/MCP tool orchestration, hardened distroless images, image signing, SLSA provenance, container SBOMs, and vulnerability scanning (#1080, #1081, #1082, #1084, #1109, #1110, #1126, #1127, #1129, #1130, #1131, #1133, #1136, #1138, #1139, #1140, #1141, #1143, #1144, #1152, #1153, #1154, #1175, #1176, #1179, #1180, #1185, #1189).
- Added deeper clinical extraction and interoperability: normalized clinical timelines, document assertion graphs, clinical event frames, medication relation decoding, concept normalization, UCUM units, free vocabulary grounding, RxNorm/ICD-10-CM/HPO linkers, CodeableConcept export, deterministic CDM extraction, OMOP CDM loader foundation, GDPR DSAR export, and severity/laterality, clinical-genomics, gastroenterology, endocrinology, nutrition/diet, and anesthesia domain coverage (#1019, #1022, #1025, #1026, #1027, #1079, #1086, #1105, #1134, #1135, #1137, #1160, #1164, #1165, #1166, #1167, #1170, #1182, #1183, #1184, #1187, #1219, #1292, #1299).
- Added multimodal and structured privacy coverage for DOCX offset extraction, plain-image redaction, DICOM header de-identification, burned-in DICOM pixel OCR redaction, redacted-PDF text-layer fidelity checks, EPUB extraction, vCard/iCalendar PHI redaction, UK health identifiers, IBAN/SWIFT/BIC identifiers, passport/MRZ validation, and additional validator-backed ID packs for Slovak, Latvian, Malay, Filipino, and Danish locales (#1093, #1098, #1106, #1107, #1108, #1112, #1128, #1142, #1163, #1171, #1173, #1186, #1188, #1406).
- Added evaluation, model, and release evidence infrastructure: streaming token classification, speculative MLX PII decoding, QLoRA smoke recipes, leakage-weighted distillation, Core ML and ONNX optimization/parity gates, OpenVINO export, paged KV-cache attention, memory-budgeted model scheduling, benchmark ledgers, active-learning gate queues, hard-negative mining, cross-lingual transfer evaluation, model-card/datasheet generation, flakiness quarantine, conformal calibration and abstention, mobile performance benchmarking, comparator matrices, load-test harnesses, and training provenance reproducibility gates (#1002, #1003, #1009, #1014, #1015, #1016, #1017, #1018, #1036, #1054, #1055, #1056, #1062, #1063, #1064, #1065, #1066, #1097, #1113, #1147, #1151, #1172, #1220).
- Added an endocrinology zero-shot domain for glycemic and thyroid-function
  measures, hormone levels, insulin regimens, metabolic findings, and endocrine
  glands, with canonical label normalization, keyword routing metadata, and
  synthetic fixture coverage (#895).
- Added `examples/gradio_deid_app.py`, an interactive Gradio demo that runs
  `deidentify` over synthetic text with a `mask`/`replace`/`hash` method
  selector and shows the redacted output alongside the detected PII entities.
  `gradio` stays an optional, example-local dependency with a graceful install
  hint, and the example is covered by import-safe smoke tests (#484).
- Added an `OPENMED_MLX_MMAP` toggle to `openmed.mlx.models.load_model`:
  safetensors weights load through MLX's memory-mapped, lazy path by default
  (keeping cold-start peak RSS low on the phone/laptop tiers), with
  `OPENMED_MLX_MMAP=0` forcing eager materialization as a documented fallback
  for debugging (#296).

### Changed

- Extended OpenMed from a Python/Swift-centered toolkit into a coordinated Python, Swift, Kotlin/Android, TypeScript, React Native, browser, REST, gRPC, and deployment release, with parity tests and shared fixtures keeping the platform surfaces aligned.
- Updated release engineering around guarded PyPI publishing, SLSA attestations, SBOMs, signed images, static OpenAPI regeneration, reproducible release metadata, baseline-aware secret scanning, and guarded mobile/container publishing so library, container, and mobile artifacts can be validated from the same source tree (#1104, #1144, #1153, #1154, #1405).

### Fixed

- Fixed optimizer-stripped assertions, explicit UTF-8 handling, JSON decoding failures, exception chaining, iOS MLX pinning, multilingual test span offsets, Pages deployment concurrency, HPO linker test adaptation, DSAR vault-key matching, and lint cleanup after the large v1.8 merge train (#1091, #1094, #1095, #1096, #1100, #1158, #1181, #1194, #1404).

### Security

- Added and strengthened no-raw-PHI logging, offline mode socket blocking, privacy-gateway redaction before external LLM calls, policy compiler coverage proofs, DP surrogate budgeting, k-anonymity/l-diversity/t-closeness enforcement, membership-inference defenses, adversarial de-identification robustness, federated leakage evaluation, secret scanning, pre-commit hook scanning, and vulnerability gates (#189, #190, #1034, #1035, #1037, #1043, #1047, #1082, #1127, #1141, #1405).

## [1.7.0] - 2026-07-01

This release summarizes 148 pull requests merged into
`release/openmed-170` after `v1.6.0`. The diff is additive overall: 483 files
changed, with no deleted or renamed files detected in the release range.

### Added

- Added lightweight multimodal document primitives, source spans, lazy handler
  registration, `redact_document`, image redaction, PDF span coordinate
  projection, Markdown/AsciiDoc offset-preserving extraction, audit-safe image,
  PDF, and DOCX metadata scrubbing, and JSONL chat-log de-identification with
  speaker pseudonymization (#555, #567, #726, #745, #755, #758).
- Added OCR engine coverage for Tesseract, PaddleOCR, EasyOCR, docTR, and test
  engines, including OCR language selection and available-engine discovery
  (#567, #717, #749, #558).
- Added CDA/C-CDA XML, HL7 v2, CSV/TSV, FHIR `$de-identify`, FHIR Bulk NDJSON,
  deterministic FHIR Bundle, FHIR `OperationOutcome`, FHIR `Provenance` /
  `AuditEvent`, deterministic `urn:uuid`, code-system provenance,
  CodeableConcept checks, and flat-table clinical entity export helpers (#566,
  #642, #631, #629, #626, #625, #553, #705, #737, #777, #784, #689, #690).
- Added clinical extraction and normalization helpers for labs, vital signs,
  medication sigs, problem lists, summary cards, microbiology labels,
  dermatology and ophthalmology domains, clinical concept labels, and clinical
  term protection, plus deterministic substance, employment, and living-status
  normalization (#552, #410, #560, #718, #683, #773, #684, #691, #698, #767).
- Added a nutrition and diet-order zero-shot domain, four canonical nutrition
  policy labels, policy-profile coverage, routing metadata, and synthetic
  fixture coverage for diet orders and feeding routes (#951).
- Added language and locale capabilities for Indonesian, Thai, Hebrew RTL,
  PESEL, Korean RRN, Unicode script detection, locale checksum registries,
  deterministic locale PHI generation, and locale-aware date/number
  normalization (#747, #746, #748, #709, #609, #610, #614, #766).
- Added de-identification runtime features: `DeidentificationResult.to_dataframe`,
  redaction preview diffs, cross-document surrogate vaults, patient-keyed date
  shifting, format-preserving identifier redaction, minimum-necessary strength
  selection, streaming incremental de-identification, typed analyze results,
  pipeline explain traces, section stamping, and per-document risk budgets
  (#706, #695, #729, #704, #778, #779, #731, #611, #727, #785, #733).
- Added CLI surfaces for policy-aware `openmed deid`, `openmed fhir bundle`,
  `openmed models recommend`, `openmed models diff`, `openmed policy diff`,
  `openmed doctor`, `openmed gates preview`, `openmed gates bundle`,
  `openmed audit`, `openmed risk`, and active-learning queue management (#741,
  #777, #721, #780, #771, #772, #775, #735, #787, #613).
- Added service features for model warm pools, dynamic batching, request
  coalescing, rate and concurrency limits, readiness/liveness endpoints,
  opt-in Prometheus metrics, and typed Python and TypeScript REST clients
  (#632, #630, #750, #742, #722, #788, #789, #756).
- Added an in-process ASGI load-test harness with configurable concurrency
  that reports requests per second, p50/p95/p99 latency, and error rate (#461).
- Added evaluation, release-gate, and risk tooling: DrugProt and public
  biomedical NER suites, i2b2 loader, multilingual golden fixtures, dataset
  cards, fixture coverage, per-section recall, result cache, leakage heatmaps,
  membership-inference
  probe, k-anonymity/l-diversity/t-closeness metrics, audit diffs, evidence
  bundles, scorecards, threshold sweeps, flaky-run detection, paired
  significance testing, calibration reliability data, utility-loss reports,
  policy-compliance suite, cross-release benchmark history diffs, nano-tier
  certification, and risk dashboard rendering (#617, #615, #743, #701, #688,
  #703, #702, #708, #725, #680, #724, #723, #740, #735, #681, #682, #752,
  #753, #754, #762, #765, #734, #764, #744, #786).
- Added model, backend, and training support for Laneformer MLX-LM, MLX INT4
  recall certification, Core ML INT8 palettized export, AWQ and GPTQ 4-bit
  quantization recipes, bitsandbytes 4-bit loading, FlashAttention/SDPA/eager
  attention selection, PyTorch MPS tuning, ONNX/WebGPU and Transformers.js
  exports, tokenizer caching, Mode-A distillation, DAPT corpus assembly, and
  ONNX/quantized artifact publishing metadata (#644, #620, #619, #627, #759,
  #760, #761, #719, #736, #790, #751, #622, #612).
- Added interop adapters for PHILTER, pyDeid, GLiNER-BioMed, LangChain, and the
  optional spaCy `openmed_deid` pipeline component (#372, #624).
- Added policy profiles and policy tooling for Australia Privacy Act, GDPR
  Article 9 health, UK ICO anonymisation, policy config diffing, and Swift
  OpenMedKit policy-driven de-identification (#769, #770, #768, #771, #685).
- Added Swift/OpenMedKit de-identification result JSON export and bundled
  policy resources for client-side policy workflows (#692, #685).
- Added examples and documentation for a first-five-minutes redaction/extraction
  to FHIR walkthrough, OpenAPI export, model manifest docs, REST clients, OCR,
  multimodal redaction, quantization exports, policy workflows, security, SBOM,
  reproducible dependencies, breach response, onboarding, community health, and
  release status contracts (#628, #694, #647, #716, #720, #1021, #409, #697).

### Changed

- `analyze_text(..., output_format="dict")` now returns a frozen
  `AnalyzeResult`; `to_dict()` and mapping access preserve the legacy dict shape
  (#611).
- PII extraction and the staged pipeline now apply clinical term protection by
  default, suppressing ambiguous PERSON/LOCATION/ORG matches that exactly match
  protected clinical vocabulary (#698).
- ConText temporality, uncertainty, and negation now use sentence/clause-bounded
  cue scope with section-aware priors and context offsets (#738, #739, #782).
- Pipeline span output can include populated `section` metadata after section
  stamping (#785).
- Lab reference-range parsing now accepts broader separators/operators and treats
  unknown explicit flags as `unknown` rather than deriving a normal/high/low
  result (#560).
- REST `/health` remains as a compatibility alias, while `/livez` and `/readyz`
  expose split liveness/readiness state and shutdown drains in-flight
  model-backed requests (#722).
- REST CORS and trusted-host handling is now deny-by-default except for exact
  configured origins and trusted hosts (#686).
- OCR auto-selection can now pick installed EasyOCR or docTR adapters in
  addition to Tesseract/PaddleOCR (#749, #558).
- Evaluation defaults now include DrugProt and biomedical NER suites, and
  leakage heatmaps now emit label-by-language matrices with totals and worst
  cells (#617, #743, #680).
- Model manifest rows now merge format lists for existing repositories and
  recognize ONNX/WebGPU and Transformers.js export formats (#736, #790).
- CI lint/test/security/build setup moved to `uv sync` / `uv run`, with GitHub
  Actions refs validated and Dependabot Actions updates limited to minor/patch
  bumps (#185, #700).
- PyTorch/HF backends can auto-select MPS on Apple Silicon when no device is set
  (#719).
- AWQ and GPTQ export paths now share synthetic quantization calibration
  metadata (#759).
- `shift_dates` documentation now describes patient-keyed stable date shifting;
  the legacy boolean remains accepted but deprecated in favor of
  `method="shift_dates"` (#704).

### Fixed

- Fixed nondeterministic audit span ordering so report serialization, hashes, and
  signatures are stable while preserving legacy verification (#645).
- Fixed date-shift parity between `python-dateutil` and fallback paths,
  including month-first English month-name dates, and aligned `uv.lock` with the
  dev extra dependency set (#616, #649).
- Fixed deterministic FHIR URN preservation during Bundle assembly (#553).
- Fixed JSON loading paths in core, eval, NER, and risk modules so corrupt JSON
  raises clearer errors or fails closed (#958).
- Fixed optional-extra diagnostics for missing `ftfy`, section detection, and
  date-shift capabilities (#781).
- Reduced numeric false positives in safety-sweep postcode-style matches by
  requiring stronger context (#783).
- Added explicit UTF-8 encodings for subprocess/file I/O paths and preserved
  exception chaining in model load failures (#1088).
- Added timeouts to `subprocess.run` calls in reproducibility hash and
  release-gate issue helpers (#1090).
- Replaced eager f-string logging with lazy logging interpolation across model,
  processing, batch, text, and utility modules (#1092).
- Fixed PII method quickstart docs for `mask`, `remove`, `replace`, `hash`,
  `shift_dates`, and `reidentify()` examples (#409).

### Security

- Added root `SECURITY.md`, private vulnerability disclosure guidance, security
  issue-template routing, security docs, and README links (#648).
- Added breach-notification runbook and breach report template with explicit
  no-raw-PHI/PII handling guidance (#1021).
- Added CycloneDX SBOM generation via `make sbom`, CI artifact upload, tagged
  release SBOM attachment, and supply-chain docs (#720).
- Added reproducible-lock GitHub Actions gate and contributing docs for pinned,
  hash-verified installs (#1083).
- Added lockfile drift, GitHub Actions ref, license-policy, and doctest-backed
  public-example gates (#693, #700, #763).
- Added PHI-safe defaults for progress callbacks, NDJSON error summaries,
  active-learning records, hashed examples, explain traces, dataset cards, and
  metadata scrubbing (#621, #737, #613, #765, #727, #701, #755).

### Dependencies

- Added optional extras and dependency policy entries for multimodal/OCR, spaCy,
  AWQ, GPTQ, MLX-LM, Kafka, PHILTER/pyDeid, TypeScript client support, and
  service clients (#555, #567, #624, #627, #644, #757, #759, #372, #756, #789).
- Updated GitHub Actions refs and maintenance dependencies, including checkout
  v7, setup-python v6, cache v6, upload-artifact v7, Ruff/pre-commit updates,
  and LangChain Core 1.x compatibility for the optional LangChain extra (#607,
  #710, #711, #712, #713, #714, #715).

### Removed

- No public files, modules, or APIs were removed in the reviewed release range.

### Upgrade Notes

- FHIR `OperationOutcome` output emits R4 `issue.expression`; legacy
  `issue.location` is accepted on input but is not emitted, and non-R4
  severities such as `info` are rejected (#566).
- `ServiceRuntime.get_loader()` returns the warm-pool proxy; use
  `get_model_loader()` when raw loader access is required (#632).
- Unsupported Core ML architectures now fail before model loading/tracing, and
  `--quantized-output` requires `--quantize int8` (#619).
- Custom OCR engines should tolerate the keyword-only `languages` parameter
  (#717).
- The canonical label set expanded with clinical concepts, which can affect
  callers enumerating exact label counts (#718).
- `format_preserve` expands the action enum/schema surface and updates schema
  fingerprints (#778).
- REST deployments using custom Host headers must configure
  `OPENMED_SERVICE_TRUSTED_HOSTS`; wildcard CORS/trusted-host settings are
  rejected (#686).
- OCR auto-selection order changed when optional EasyOCR or docTR engines are
  installed (#749, #558).

## [1.6.0] - 2026-06-22

### Added

- Added a policy-aware de-identification runtime with canonical `OpenMedSpan` schema contracts, a ten-stage `Pipeline`, detector arbitration/cascade routing, calibrated per-label/language/policy thresholds, deterministic safety sweep backstops, and six bundled policy profiles (`hipaa_safe_harbor`, `hipaa_expert_review_assist`, `gdpr_pseudonymization`, `research_limited_dataset`, `strict_no_leak`, `clinical_minimal_redaction`).
- Added signed, reproducible de-identification audit reports with span provenance, residual-risk metadata, reproducibility hashes, and optional HMAC signatures.
- Added re-identification risk reporting and adversarial re-identification benchmark support, including `openmed benchmark pii --attack reid`.
- Added a leakage-first evaluation harness with `BenchmarkReport`, synthetic golden de-identification fixtures, public/reference dataset adapters, DUA-gated corpus stubs, SHIELD comparison-suite support, weak labeling utilities, cold-start latency, and deterministic bootstrap confidence intervals.
- Added release-gate infrastructure for v1.6.0 model readiness: last-green baselines, calibration artifacts, G1a-G8 signed gate reports, quantization recall-delta checks, generated status/leaderboard pages, and a fail-closed release-gates workflow.
- Added clinical and interoperability utilities: ConText temporality and uncertainty axes, OHDSI Athena/Usagi ingestion, a Presidio adapter, and a deterministic FHIR R4 transaction/batch Bundle assembler.
- Added a cardiology zero-shot label-map domain (`CardiacFinding`, `ECGFinding`, `EjectionFraction`, `CardiacProcedure`, `CardiacDevice`, `Anatomy`) plus cardiology keyword routing metadata for future model registration. Public model suggestions continue to fall back to existing general medical models until a cardiology model is registered.
- Added a canonical `models.jsonl` manifest, manifest refresh workflow, manifest-driven Hugging Face model card generation, and HF publishing support for converted MLX/CoreML artifacts.
- Added a packaged `openmed` CLI surface with benchmark and calibration commands, plus a de-identification cookbook notebook and an offline clinical NER families example.
- Added governance, compliance, security, device-tier, FAQ, API reference, release-channel, status, leaderboard, and notebook documentation.

### Changed

- `deidentify()` now routes through the staged policy pipeline and accepts policy, calibration, threshold, and audit controls. When `audit=True`, it returns an audit report rather than the regular `DeidentificationResult`.
- `deidentify(..., keep_mapping=True)` now emits unique placeholders for repeated entities of the same type, such as `[NAME]` and `[NAME_2]`, so re-identification round trips can distinguish them.
- Label metadata now carries policy labels, HIPAA Safe Harbor mappings, risk levels, and ID-number subtype hints while keeping canonical labels stable.
- Benchmark steady-state latency now excludes cold start while preserving `latency.cold_start_ms` in reports.
- PyPI publishing now uses a single guarded tag/manual `publish.yml` workflow; the duplicate release workflow was removed.
- Release metadata now derives changelog sections and expected SemVer bumps from Conventional Commits.
- Python linting/formatting moved to Ruff and pre-commit, Swift formatting moved to checked-in `swift-format` scripts, and CI now enforces the updated repo policy, lint, tests, security, secret-scan, Swift-format, and release-gate jobs.
- Packaging now includes the model manifest, release-gate baseline, policy/schema JSON, `LICENSE`, and `NOTICE`.

### Fixed

- Fixed `method="shift_dates"` to recognize canonical date labels before redaction, so lowercase `date` output from the default English PII model and `date_of_birth` labels are shifted instead of masked; `keep_mapping` no longer treats shifted dates as mask placeholders.
- FHIR Bundle assembly now rejects duplicate `ResourceType/id` values instead of silently overwriting the earlier resource in the internal reference map. Duplicate resources raise a `ValueError` that names the colliding key, preventing downstream references from being rewritten to the wrong Bundle entry.
- REST/MCP request schemas now accept `ar`, `ja`, and `tr` for the `lang` field. These languages have published PII models and are listed in `SUPPORTED_LANGUAGES`, but the `lang` `Literal` in `openmed/service/schemas.py` was never updated, so the service rejected them with a 422 even though the Python API and the models worked. The four `lang` annotations now share a single `PIILanguage` alias kept in sync with `SUPPORTED_LANGUAGES` (guarded by a regression test).
- Fixed case-insensitive `trust_remote_code` allowlist matching for first-party and environment-configured privacy-filter repositories.
- Fixed Feb 29 date shifting when `keep_year=True` targets a non-leap year.
- Fixed REST oversized-text handling with `OPENMED_SERVICE_MAX_TEXT_LENGTH` (default `1_000_000` characters).
- Fixed `BatchProcessor.iter_process` so `batch_size` is honored while preserving output order.
- Fixed duplicate benchmark fixture IDs, duplicate benchmark CLI registration, release-gate behavior when no candidate report is present, and repo-policy ignored-file handling.
- Fixed user-controlled HTML formatter escaping and validation false positives for legitimate long non-ASCII/CJK clinical text.
- Fixed reversible `remove` mappings and repeated entity-type re-identification round trips when `keep_mapping=True`.

### Security

- Added a protected `hf-publish` environment and `HF_WRITE_TOKEN` policy for model publishing.
- Added dependency license policy, `pip-audit` security gate with time-boxed ignores, and gitleaks CI/pre-commit secret scanning with a canary fixture.
- Hardened de-identification audit report signing so `AuditReport.sign()` and `AuditReport.verify()` require a non-empty HMAC key. `None`, empty strings, and empty byte strings now raise `ValueError` instead of producing or accepting weak signatures.

### Tests

- Added FHIR Bundle regression coverage for empty resource lists across transaction, collection, and batch Bundles, and for dangling references that should remain unchanged when the referenced resource is absent from the Bundle.

### Notes

- `shift_dates` remains available as a compatibility alias; prefer `method="shift_dates"` in new code.
- REST clients sending more than `OPENMED_SERVICE_MAX_TEXT_LENGTH` characters now receive a 422 response unless the limit is raised.
- Full SHIELD/DUA datasets require approved or user-supplied access paths; restricted corpus rows are not vendored.
- Release-gate candidates for v1.6.0 need release metadata, calibration evidence for masking/replacement profiles, span fixtures for G8, and quantization evidence for quantized formats.

## [1.5.5] - 2026-06-08

### Added

- Added batch PII extraction and de-identification support through `BatchProcessor(operation="extract_pii")` and `BatchProcessor(operation="deidentify")`, including document-level `batch_size` chunking, shared loader/pipeline reuse, tests, docs, and a runnable example.
- Added REST service model lifecycle controls with `GET /models/loaded`, `POST /models/unload`, request-level `keep_alive`, `OPENMED_SERVICE_KEEP_ALIVE`, and model-loader cache release helpers.
- Added chunked Swift/OpenMedKit PII extraction for long OCR text and refreshed the OpenMed Scan Demo clinical document flow with updated sample text, a printable sample PDF, and a generator script.
- Added a project mascot, brand assets in `docs/brand/`, and an animated on-device PII de-identification demo (`docs/brand/openmed-pii-demo.gif`).
- Added README translations in 13 languages with a language switcher: zh-CN, es, fr, de, it, pt, nl, ar, hi, te, ja, tr, fa.

### Changed

- Batched privacy-filter inference now accepts list inputs across Torch and MLX paths and forwards batching controls to the underlying pipelines.
- The OpenMed Scan Demo now unloads inactive MLX runtime families when switching engines, sequences selected and secondary PII engine runs explicitly, improves OCR line ordering, and expands entity category mapping.
- README and service/model-loader documentation now cover batch PII operations and model unloading behavior.
- Overhauled the README with a visual hero, brand badges, Apple Silicon/Swift/iOS entry points, an OpenMed-vs-cloud comparison table, and a Mermaid flow diagram.

### Fixed

- Improved Swift structured PII recovery for clinical discharge summaries, including surname-first names, member and insurance IDs, account/encounter/document IDs, NPI values, PCP/signed-provider sections, and overlap deduplication.

## [1.5.2] - 2026-05-27

### Security

- Hardened the privacy-filter dispatcher to refuse `trust_remote_code=True` for model identifiers outside an explicit allowlist of first-party OpenAI/OpenMed privacy-filter family models (`openai/privacy-filter`, `OpenMed/privacy-filter-multilingual`, `OpenMed/privacy-filter-nemotron`). Previously, any HuggingFace repository whose name contained the substring `privacy-filter` would be loaded with custom-code execution enabled, allowing remote code execution by anyone able to control the `model_name` parameter on `/pii/extract` or `/pii/deidentify`. Operators with custom fine-tunes of the privacy-filter family can extend the allowlist via the `OPENMED_TRUSTED_REMOTE_CODE_MODELS` environment variable (comma-separated repo IDs).
- Changed `PrivacyFilterTorchPipeline`'s `trust_remote_code` default from `True` to `False`. The first-party dispatcher (`openmed.core.backends.create_privacy_filter_pipeline`) opts in explicitly only for allowlisted models.

### Changed

- README, docs, and website version surfaces now point at `1.5.2`.

### Fixed

- Fixed raw HuggingFace-to-MLX conversion for the OpenAI Privacy Filter family (`openai/privacy-filter`, `OpenMed/privacy-filter-nemotron`, and `OpenMed/privacy-filter-multilingual`) by casting BF16 tensors to float32 before NumPy conversion, remapping OPF/Nemotron checkpoints into the OpenMed MLX runtime layout, fusing Q/K/V projections, preserving classifier bias, and validating converted weight keys/shapes before artifact save.

### Tests

- Added `tests/unit/test_privacy_filter_security.py` covering the identifier matcher, allowlist gate, env-var override, local-artifact trust, and dispatcher opt-in.
- Added HTTP-level regression tests in `tests/unit/service/test_api.py` that POST the attacker-controlled `model_name` payload to `/pii/extract` and `/pii/deidentify` and verify the privacy-filter dispatcher is never reached.
- Added MLX converter regressions for BF16 NumPy conversion, OPF weight remapping, QKV fusion order, and partial-QKV rejection.

## [1.5.1] - 2026-05-21

### Changed

- README, docs, website, and Apple demo version surfaces now point at `1.5.1`.
- Prepared the patch release metadata for the tag-driven build and publish workflow.

## [1.5.0] - 2026-05-18

### Added

- Arabic (`ar`), Japanese (`ja`), and Turkish (`tr`) PII extraction support in the Python SDK, including language defaults, localized regex patterns, fake replacement data, and anonymizer locale routing.
- Registry entries for all API-visible Arabic, Japanese, and Turkish PII source checkpoints: 2 Arabic, 3 Japanese, and 32 Turkish models.
- Preconverted MLX routing for the 28 supported Arabic, Japanese, and Turkish PII `-mlx` repositories so `OpenMedConfig(backend="mlx")` can resolve uploaded artifacts directly.
- Turkish TCKN checksum validation plus context-aware Arabic and Japanese national ID patterns.

### Changed

- README, docs, website, and Apple demo version surfaces now point at `1.5.0`.
- Faker anonymization now falls back to `en_US` with a warning if a requested locale is unavailable at runtime.

### Fixed

- Turkish street-address matching now accepts both descriptor-first forms such as `Cadde İnönü 12` and common Turkish name-first forms such as `Atatürk Caddesi 12`.

### Tests

- Added language constant/default routing, model registry count, MLX mapping, anonymizer locale, and multilingual PII regression coverage for Arabic, Japanese, and Turkish.

## [1.4.1] - 2026-05-17

### Changed

- README, docs, website, and Apple demo version surfaces now point at `1.4.1`.

### Fixed

- `ModelLoader` now resolves existing filesystem paths before prepending the default Hugging Face org, so local model directories load correctly.
- Local model paths now set `local_files_only=True` across config, tokenizer, model, pipeline, and max-length probing to keep offline and air-gapped inference fully local.
- `analyze_text()` now accepts `model_id` as an alias for `model_name`, including local directory paths.

### Tests

- Added unit coverage for local path resolution, local-only loading, and `model_id` alias handling.

## [1.4.0] - 2026-05-04

### Added

- **OpenMed Multilingual Privacy Filter family**, registered across PyTorch and MLX:
  - `OpenMed/privacy-filter-multilingual` — PyTorch / Transformers (CPU + CUDA).
  - `OpenMed/privacy-filter-multilingual-mlx` — MLX full-precision (Apple Silicon).
  - `OpenMed/privacy-filter-multilingual-mlx-8bit` — MLX 8-bit quantized (Apple Silicon and OpenMedKit demos).
  These artifacts use the OpenAI Privacy Filter architecture and officially support 16 languages through the OpenMed multilingual PII corpus.
- **Python MLX routing for multilingual Privacy Filter artifacts**:
  - `_MLX_MODEL_MAP` entries for the full and 8-bit multilingual MLX repo IDs.
  - `privacy-filter-multilingual` and `multilingual-privacy-filter` MLX family aliases, both resolving to the existing OpenAI Privacy Filter model class and BIOES decoder.
  - Family-aware Torch fallback so multilingual MLX model names substitute `OpenMed/privacy-filter-multilingual` on non-MLX hosts instead of the OpenAI baseline.
- **Multilingual Privacy Filter Studio** in `examples/privacy_filter_multilingual_studio/`, a web demo comparing the OpenAI baseline, OpenAI Nemotron Privacy Filter, and OpenMed Multilingual Privacy Filter with English, French, and Arabic examples.
- **OpenMed Scan Demo multilingual mode** with `OpenMed/privacy-filter-multilingual-mlx-8bit`, a three-engine picker, EN/FR/AR sample buttons, and new French/Arabic scanned demo documents for screenshot-ready flows.
### Changed

- Privacy Filter docs and README now describe three Privacy Filter families and label the multilingual model as **OpenMed Multilingual Privacy Filter**.
- OpenMedKit and demo version surfaces now point at `1.4.0`.
- The scan demo clears previous annotation windows whenever the language/sample changes, avoiding stale entities from earlier model runs.
- The multilingual web studio scan animation now performs a single top-to-bottom pass while redacting line by line, matching the stronger visual rhythm of the original Privacy Filter Studio.

### Fixed

- Improved Swift model-download handling so stale cached 401/404 responses cannot masquerade as `openmed-mlx.json` manifests after a public model becomes available.
- Tightened stale-result invalidation in iOS and web demo flows so slower previous model runs cannot overwrite a newly selected language/sample.

### Tests

- Added Python unit coverage for multilingual MLX backend selection, family-aware Torch fallback, and MLX Privacy Filter family dispatch aliases.
- Rebuilt the OpenMed Scan Demo after the multilingual 8-bit integration.

## [1.3.0] - 2026-04-27

### Added

- **Faker-backed PII anonymization engine** (`openmed.core.anonymizer`):
  - `Anonymizer` class with cached per-locale Faker instances, deterministic seeding (`hashlib.blake2b`), and label-keyed generator dispatch.
  - `AnonymizerConfig` dataclass for advanced configuration.
  - Locale resolution map (`LANG_TO_LOCALE`) covering all nine OpenMed languages; Telugu falls back to `en_IN` with a one-time `UserWarning`.
  - Format-preserving helpers for phone numbers (digit-group lengths preserved), dates (separator/ordering preserved), emails (domain preserved), and generic IDs.
  - Custom Faker providers for clinical/national IDs where Faker's built-ins are missing or incorrect: `AadhaarProvider` (Verhoeff checksum), `GermanSteuerIdProvider`, `MedicalRecordNumberProvider`, `NPIProvider`. Faker's built-ins are reused for `pt_BR.cpf`/`cnpj`, `nl_NL.ssn` (BSN), `fr_FR.ssn` (NIR), `it_IT.ssn` (Codice Fiscale), and `es_ES.nie` after empirical verification against OpenMed's existing checksum validators.
  - `register_clinical_provider()` and `register_label_generator()` for extending coverage.
- **Canonical PII label taxonomy** (`openmed.core.labels`):
  - `CANONICAL_LABELS` set with 47 canonical labels in `UPPER_SNAKE_CASE`.
  - `normalize_label()` maps English lowercase, the 52 Portuguese UPPERCASE labels, BIOES-tagged variants (`B-NAME`, `I-DATE`), and arbitrary mixed-case forms to a single canonical form.
- **Unified privacy-filter dispatch** (`openmed.core.backends`):
  - `select_privacy_filter_backend()`, `resolve_privacy_filter_model()`, and `create_privacy_filter_pipeline()` route privacy-filter requests to MLX on Apple Silicon and PyTorch elsewhere with a one-time `UserWarning` when an MLX-only artifact name (`OpenMed/privacy-filter-mlx*`) is substituted with `openai/privacy-filter` on non-Mac hosts.
  - `extract_pii()` and `deidentify()` now route privacy-filter models through this dispatcher, skipping regex smart-merging since the model already does Viterbi-constrained BIOES decoding.
- **PyTorch privacy-filter wrapper** (`openmed.torch.PrivacyFilterTorchPipeline`):
  - Loads `openai/privacy-filter` (or any compatible HuggingFace fine-tune) via `transformers.AutoModelForTokenClassification` with auto device selection (CUDA → CPU).
  - Output entity-dict shape matches the MLX pipeline so the rest of OpenMed is backend-agnostic.
- **Shared decoding utilities** (`openmed.core.decoding`):
  - `TokenLabelInfo`, `build_label_info`, `viterbi_decode`, `labels_to_token_spans`, `zero_viterbi_biases`, `VITERBI_BIAS_KEYS` extracted from the MLX pipeline so the Torch wrapper reuses the same BIOES Viterbi decoder.
  - `trim_span_whitespace`, `refine_privacy_filter_span` for span post-processing across both backends.
- **`deidentify()` keyword arguments**: `consistent: bool`, `seed: Optional[int]`, `locale: Optional[str]` for deterministic, locale-overridable obfuscation. Passing `seed=` alone implies `consistent=True`.
- **Portuguese (`pt`) accepted by REST API schemas** in `openmed/service/schemas.py` (was previously library-only despite full core support).
- **Documentation**: new [Anonymization Guide](docs/anonymization.md) covering the Faker engine, locale table, determinism modes, format preservation, clinical-ID checksum sources, and the privacy-filter family.
- **Examples**:
  - `examples/obfuscation_demo.py` — random vs deterministic surrogates, locale walkthrough, format-preserving phone numbers, pt_BR CPF generation with checksum verification.
  - `examples/privacy_filter_unified.py` — same `extract_pii()` / `deidentify()` call works on Apple Silicon (MLX) and Linux (PyTorch); compares the OpenAI baseline against the Nemotron-PII fine-tune side-by-side.
  - `examples/privacy_filter_studio/` — interactive FastAPI + static web studio for two-pane PII masking/randomization with sample clinical notes, highlighted entities, backend/model status, and an explicit first-run download toggle.
- **Nemotron-PII fine-tune of the OpenAI Privacy Filter**, registered as three new model IDs that route through the existing privacy-filter pipeline (same architecture, different training data):
  - `OpenMed/privacy-filter-nemotron` — PyTorch / Transformers (CPU + CUDA).
  - `OpenMed/privacy-filter-nemotron-mlx` — MLX full-precision (Apple Silicon).
  - `OpenMed/privacy-filter-nemotron-mlx-8bit` — MLX 8-bit quantized (Apple Silicon).
  These checkpoints **are** the OpenAI Privacy Filter architecture (gpt-oss-style sparse-MoE transformer with local attention, sink tokens, RoPE+YaRN, tiktoken `o200k_base`) fine-tuned on the [Nemotron PII dataset](https://huggingface.co/datasets/nvidia/Nemotron-PII-v1). They reuse `OpenAIPrivacyFilterForTokenClassification` and `PrivacyFilterMLXPipeline` unchanged — no new architecture code needed.
- **`_MLX_MODEL_MAP` entries** for the two new Nemotron MLX repo IDs in `openmed.mlx.inference`.
- **Aliases for the new family in `_SUPPORTED_TOKEN_CLASSIFICATION_MODEL_TYPES`** (`privacy-filter-nemotron`, `nemotron-privacy-filter`) — both resolve to the existing `openai-privacy-filter` family so a Nemotron-fine-tune MLX artifact can ship with either family identifier in its manifest and still dispatch correctly.
- **Family-aware Torch fallback** in `openmed.core.backends`:
  - New `_TORCH_FALLBACK_BY_FAMILY` table and `_torch_fallback_for()` helper.
  - An MLX-only Nemotron request on a non-Apple-Silicon host now substitutes `OpenMed/privacy-filter-nemotron` instead of the unrelated default `openai/privacy-filter`, so the user gets the training distribution they asked for. A one-time `UserWarning` names the substitute.
  - Adding a future fine-tune that should fall back to its own PyTorch repo is a one-line addition to `_TORCH_FALLBACK_BY_FAMILY`.
- **Nemotron MLX classifier-head bias support**: `OpenAIPrivacyFilterForTokenClassification` now honors `classifier_bias` / `unembedding_bias` in artifact configs, while keeping the original OpenAI checkpoint bias-less by default.
- **Swift OpenMedKit privacy-filter classifier-head bias support**: the native MLX artifact loader now decodes `classifier_bias` / `unembedding_bias` and builds the Privacy Filter head with a learned bias when Nemotron-PII artifacts require it.

### Changed

- **`method="replace"` upgraded in place** to use the new Faker-backed `Anonymizer`. Surrogates are now locale-aware (e.g. German names for `lang="de"`, Portuguese phones for `lang="pt"`), format-preserving, and optionally deterministic. The previous tiny static `LANGUAGE_FAKE_DATA` lists are kept as a deprecated fallback used only when a Faker locale is unavailable.
- **Privacy filter book demo** (`examples/privacy_filter_book/app.py`) migrated to `PrivacyFilterTorchPipeline` for the CPU side, replacing the inline `AutoTokenizer`/`AutoModelForTokenClassification`/`pipeline` triple.
- **MLX inference module** trimmed: BIOES Viterbi (≈280 lines) and span-refinement helpers moved to `openmed.core.decoding`. Behavior unchanged.
- **Privacy Filter Studio** keeps model loading cache-only unless downloads are explicitly allowed, then restores the caller's Hugging Face offline environment after loading.
- **OpenMed Scan Demo privacy-filter option** now points at `OpenMed/privacy-filter-nemotron-mlx-8bit` and labels the engine as OpenAI Nemotron Privacy Filter throughout the picker, download events, and README.

### Breaking Changes

- **`faker>=22.0` is now a required core dependency**. Slim installs that skip the ML extras will still pull Faker (~3 MB).
- **`method="replace"` outputs no longer come from the prior hardcoded list** (`["Jane Smith", "John Doe", "Alex Johnson", "Sam Taylor"]`, etc.). Any test or downstream code asserting on those exact strings must either pass `consistent=True, seed=<value>` and update expected output, or assert non-equality with the original. All other methods (`mask`, `remove`, `hash`, `shift_dates`) are unchanged.
- **Privacy-filter routing through `extract_pii()`** skips regex smart-merging by design. Users who previously chained the low-level MLX pipeline with `merge_entities_with_semantic_units()` manually may see different entity counts; the new path produces cleaner spans because the model's Viterbi decoder already enforces BIOES validity.

### Tests

- New tests across `tests/unit/core/test_labels.py` (102), `tests/unit/core/test_anonymizer.py` (171, includes per-locale checksum validation across 100s of generated IDs), `tests/unit/test_privacy_filter_routing.py` (22 — backend selection, family-aware Torch fallback, dispatch, integration), Nemotron parametrisation of the existing privacy-filter MLX dispatch test (`tests/unit/mlx/test_privacy_filter_mlx.py::test_dispatches_privacy_filter_pipeline`), and Portuguese obfuscation regressions in `tests/unit/test_pii_multilingual_regression.py` (3).
- Swift OpenMedKit coverage for `classifier_bias` / `unembedding_bias` config decoding, Nemotron-biased Privacy Filter forward shape, and the baseline bias-less head.
- Focused privacy/anonymization suite: 458 passed, 6 skipped, 11 pre-existing span-validation warnings.

## [1.2.0] - 2026-04-24

### Added

- **Expanded Python MLX runtime support** for OpenMed MLX artifacts beyond classic token classification, including GLiNER span NER, GLiClass zero-shot classification, GLiNER-Relex relation extraction, and OpenAI Privacy Filter artifacts.
- **Native OpenAI Privacy Filter MLX pipeline** with tiktoken-compatible tokenization, byte-offset reconstruction, BIOES/Viterbi decoding, model-led span repair, and support for the public `OpenMed/privacy-filter-mlx` and `OpenMed/privacy-filter-mlx-8bit` artifacts.
- **Native Swift OpenMedKit GLiNER-family APIs**:
  - `OpenMedZeroShotNER`
  - `OpenMedZeroShotClassifier`
  - `OpenMedRelationExtractor`
- **Native Swift MLX DeBERTa-v2/v3 and Privacy Filter runtimes** for local inference on Apple Silicon macOS and physical iPhone/iPad devices.
- **Self-contained OpenMed MLX artifact handling** for `task`/`family` manifests, tokenizer assets, `weights.safetensors`, and `weights.npz` fallback paths.
- **OpenMed Scan Demo**: a guided iPhone workflow for document capture/sample loading, OCR review, PII de-identification, clinical extraction, summary review, model preparation, and PII engine comparison.
- **OpenMedDemo Privacy Filter option** so macOS/iOS users can test the public OpenAI Privacy Filter MLX artifact alongside OpenMed PII models.
- **App privacy readiness assets** for the scan demo, including a privacy manifest and camera usage copy for local document scanning.

### Changed

- Improved Apple model download/caching behavior so MLX artifacts are prepared once and reused offline from cache.
- Removed Hugging Face token UI and token persistence from demo flows now that release artifacts are public.
- Updated PII post-processing so Privacy Filter regex logic repairs model-predicted spans without inventing unsupported semantic labels.
- Refreshed OpenMedKit documentation and examples for native MLX artifacts, Swift package usage, and on-device Apple workflows.

### Fixed

- Reduced iOS memory pressure in the Privacy Filter MLX loader by tightening the Swift model loading path.
- Fixed local MLX artifact loading and model-store readiness checks for public Hub artifacts.
- Tightened PII entity merging and privacy-filtering tests around model/pattern span interactions.

### Tests

- Added Python unit coverage for MLX custom-task dispatch, Privacy Filter inference/decoding, artifact loading, and PII privacy-filter post-processing.
- Added Swift unit coverage for MLX artifact validation, DeBERTa/GLiNER-family runtime setup, Privacy Filter decoding, sample OCR assets, and post-processing behavior.

## [1.1.0] - 2026-04-20

### Added

- **Portuguese PII and de-identification support** via `lang="pt"`
  - Registered 31 API-visible Portuguese PII checkpoints from the OpenMed Hugging Face collection
  - Default Portuguese model: `OpenMed/OpenMed-PII-Portuguese-SnowflakeMed-Large-568M-v1`
  - Added Portuguese regex/semantic patterns for dates, phones, CPF, CNPJ, street addresses, and postcodes
  - Added CPF and CNPJ checksum validators, Portuguese fake replacement data, and localized date shifting
- **Portuguese docs and examples**
  - Updated multilingual PII documentation from 8 to 9 languages and from 179 to 210 PII models
  - Added a Portuguese model-card/README one-liner and smoke-example coverage

### Changed

- Expanded PII label normalization and replacement mapping for CPF/CNPJ and Portuguese model labels.

## [1.0.0] - 2026-04-03

### Added

- **Apple MLX inference backend** for hardware-accelerated NER on Apple Silicon
  - `openmed.mlx.models.bert_tc`: Pure MLX BERT implementation with token-classification head
  - `openmed.mlx.inference`: MLX NER pipeline producing HuggingFace-compatible output format
  - `openmed.mlx.convert`: CLI tool to convert HuggingFace token-classification models to MLX format with optional 4/8-bit quantization
  - Supports BIO tag decoding with `simple`, `first`, `average`, and `max` aggregation strategies
  - Auto-detection: prefers MLX on Apple Silicon when available, falls back to HuggingFace/PyTorch
- **CoreML export** for iOS and macOS deployment
  - `openmed.coreml.convert`: CLI tool to convert HuggingFace models to CoreML `.mlpackage` format
  - Supports flexible sequence lengths via `ct.RangeDim`, float16/float32 precision
  - Embeds `id2label` mapping in model metadata for self-contained deployment
- **Swift package: OpenMedKit** (`swift/OpenMedKit/`)
  - SPM package for iOS 16+ / macOS 13+ with CoreML-based NER inference
  - `NERPipeline`: CoreML inference with softmax → BIO decoding → entity extraction
  - `PostProcessing`: BIO tag grouping with first/average/max aggregation strategies
  - `EntityPrediction`: Swift equivalent of Python's EntityPrediction dataclass
  - Uses `swift-transformers` for HuggingFace-compatible tokenization
  - Includes unit tests for BIO decoding and aggregation strategies
- **Backend abstraction layer** (`openmed.core.backends`)
  - `InferenceBackend` protocol with `is_available()` and `create_pipeline()` interface
  - `HuggingFaceBackend` and `MLXBackend` implementations
  - `get_backend()` auto-detection with explicit override via `config.backend`
- **New optional dependency groups**: `pip install openmed[mlx]` and `pip install openmed[coreml]`
- **Pilot model**: `OpenMed-PII-SuperClinical-Small-44M-v1` as conversion and testing target
- **37 new tests** for backends, MLX conversion key remapping, MLX pipeline output format, CoreML module structure

### Changed

- Added `backend` field to `OpenMedConfig` (None/auto, "hf", "mlx")

### Documentation

- Updated README, CHANGELOG, and website for the `v1.0.0` release

## [0.6.4] - 2026-03-24

### Added

- **Aadhaar national ID support** for Hindi and Telugu PII detection
  - Added Verhoeff checksum validator (`validate_aadhaar`) for 12-digit Aadhaar numbers
  - Added Aadhaar patterns with context-aware scoring to Hindi and Telugu pattern libraries
- **PII accuracy test suite** (`tests/unit/test_pii_accuracy.py`)
  - Validation-failure confidence penalty tests
  - Pattern tightening regression tests (postal codes, phone numbers, Steuer-ID)
  - Confidence calibration verification
  - New normalize_label coverage tests

### Changed

- **`_fix_entity_spans` now Unicode-aware** — replaced `.isalnum()` with `unicodedata.category` check covering letters, combining marks, and numbers; capped forward extension at 10 characters; removed redundant `.strip()` that caused text-mismatch false positives
- **Quality gate text-mismatch relaxed** — whitespace-only differences (common after span normalization) are now downgraded to INFO level instead of WARNING
- **Failed pattern validation now penalized in merged confidence** — unvalidated patterns contribute only 10% weight (down from 40%) in the model/pattern confidence blend
- **`normalize_label` expanded** with `bsn`, `dni`, `nie`, `aadhaar` → `national_id`; `mrn` → `medical_record`; `account_number` → `account`; `credit_debit_card` → `payment_card`

### Fixed

- **French postal code pattern** tightened from bare `\d{5}` to range-constrained `01-95 + DOM-TOM 971-976` prefixes — reduces false positives from medical codes
- **German Steuer-ID pattern** tightened to reject leading-zero numbers (`[1-9]\d{10}`); base_score raised to 0.35
- **German postal code pattern** tightened to exclude `00xxx` range
- **German phone pattern** now requires at least 4 digits after area code, reducing short-number false positives
- **French NIR base_score** raised from 0.4 to 0.55 to reflect high structural specificity with validator

### Documentation

- Updated README, CHANGELOG, and website for the `v0.6.4` release

## [0.6.3] - 2026-03-19

### Added

- **Span-boundary quality gates** (`openmed.core.quality_gates`)
  - `validate_entity_spans()` checks start < end, in-bounds, text-match, and zero-length invariants for every entity after tokenizer repair and smart merging
  - `detect_overlapping_entities()` returns pairs of overlapping character spans for informational use
  - `SpanValidationWarning` emitted on violations — warn-only, never silently drops entities
  - Integrated into `OutputFormatter.format_predictions()` (after `_fix_entity_spans`) and `extract_pii()` (after smart merging)
- **Multilingual PII regression test suite** (`tests/unit/test_pii_multilingual_regression.py`)
  - Golden-input regression tests for all 8 supported languages (en, fr, de, it, es, nl, hi, te)
  - Validates entity type detection, span text matching, confidence thresholds, and smart merging boundaries
  - 31 deterministic test cases using mocked model output
- **Span-boundary guard tests** (`tests/unit/test_quality_gates.py`)
  - 19 tests covering valid entities, inverted/zero-length spans, out-of-bounds, text mismatch, overlap detection, and integration with `_fix_entity_spans`
- **Label-map consistency tests** (`tests/unit/ner/test_label_map_consistency.py`)
  - Validates `defaults.json` domain invariants (at least 1 label per domain, no case-insensitive duplicates, `generic` domain exists)
  - `normalize_label()` idempotency checks across all known label variants
  - Specificity hierarchy validation against `is_more_specific()`
  - All PII `entity_types` in `OPENMED_MODELS` recognized and idempotent under `normalize_label()`
  - At least one PII model per supported language in the registry

### Changed

- Updated website model count from 640+ to 750+

### Documentation

- Updated README, website copy, and CHANGELOG for the `v0.6.3` release

## [0.6.2] - 2026-03-10

### Added

- **Dutch, Hindi, and Telugu PII support**
  - `extract_pii()` and `deidentify()` now accept `lang="nl"`, `lang="hi"`, and `lang="te"`
  - Added sparse public registry entries for:
    - `OpenMed/OpenMed-PII-Dutch-SuperClinical-Large-434M-v1`
    - `OpenMed/OpenMed-PII-Hindi-SuperClinical-Large-434M-v1`
    - `OpenMed/OpenMed-PII-Telugu-SuperClinical-Large-434M-v1`
  - Added locale-aware patterns for Dutch BSN, Dutch postcodes, India PIN codes, localized month names, and day-first date shifting
  - Added Dutch BSN checksum validation and locale-specific fake replacement data for `nl`, `hi`, and `te`
  - Added `examples/pii_multilingual_new_languages.py` for registry, regex, and live-model smoke coverage
- **REST service runtime hardening**
  - Added `openmed.service.runtime.ServiceRuntime` for shared per-process config and model-loader reuse
  - Added `OPENMED_SERVICE_PRELOAD_MODELS` to warm selected models at startup
  - Added structured validation/bad-request/timeout/internal-error JSON envelopes for non-2xx responses
  - Added request timeout enforcement around blocking inference work
- **Testing coverage**
  - Added regression tests for Dutch, Hindi, and Telugu routing, patterns, fake data, date handling, and entity merging
  - Added REST service tests for validation errors, timeout behavior, shared-loader reuse, preload parsing, and the new `lang` values

### Changed

- Expanded the multilingual PII catalog from 176 to 179 models across 8 languages
- `get_pii_models_by_language()` now returns sparse public releases for `nl`, `hi`, and `te` while keeping English filtering correct
- `ModelLoader.create_pipeline()` now caches created pipelines for repeated requests with identical parameters
- REST schemas now validate model names, confidence thresholds, extra fields, and the legacy `shift_dates` alias more strictly
- Updated multilingual examples, notebook guidance, website copy, and install snippets to reflect the 8-language / 179-model PII catalog and `uv pip install "openmed[hf]"`

### Fixed

- Smart semantic-merge resolution no longer lets weaker model labels overwrite stronger validated pattern labels
- Localized Dutch, Hindi, and Telugu month-name parsing now falls back correctly during date shifting instead of relying only on `dateutil`
- Dutch phone, BSN, and street-address patterns were tightened after live smoke review to reduce overlap and improve entity labeling

### Documentation

- Updated README, REST service docs, website copy, notebook index, and the multilingual PII notebook for the `v0.6.2` release

## [0.6.1] - 2026-03-01

### Added

- **Dockerized REST MVP** for OpenMed service use-cases
  - New FastAPI service module at `openmed.service`
  - `GET /health` endpoint for service status and active profile reporting
  - `POST /analyze` endpoint mapped to `analyze_text(..., output_format="dict")`
  - `POST /pii/extract` endpoint mapped to `extract_pii(...)`
  - `POST /pii/deidentify` endpoint mapped to `deidentify(...)`
- **Container runtime support**
  - New CPU-focused `Dockerfile` for service deployment
  - Added `.dockerignore` for smaller build contexts
- **Service validation tests**
  - New unit tests covering endpoint success/failure paths, schema validation, and profile selection

### Changed

- Added optional `service` dependency extra in `pyproject.toml` (`fastapi`, `uvicorn[standard]`)
- Expanded `dev` extra with API test dependencies (`fastapi`, `httpx`)

### Documentation

- Added REST service guide: `docs/rest-service.md`
- Added MkDocs navigation entry for REST service docs
- Updated README with REST API and Docker usage examples

## [0.6.0] - 2026-02-23

### Removed

- **CLI and TUI surfaces removed**: OpenMed is now a Python API-first package
  - Removed `openmed` console entrypoint from package metadata
  - Removed `openmed.cli` and `openmed.tui` modules
  - Removed zero-shot CLI modules under `openmed.zero_shot.cli`
  - Removed `cli_main` from the top-level `openmed` public API

### Changed

- Updated package metadata to remove CLI/TUI extras (`cli`, `tui`)
- Updated docs and website content to API-only guidance
- Consolidated PyPI publishing into a single tag-driven workflow (`publish.yml`)
- Updated release tooling to use `openmed/__about__.py` as the version source of truth

## [0.5.8] - 2026-02-19

### Fixed

- **PII replace label mapping coverage**:
  - Added robust normalization map so replacement data is generated for label variants (`first_name`, `last_name`, `dob`, `postal_code`, etc.)
  - Expanded locale fake-data dictionaries with `FIRST_NAME`, `LAST_NAME`, and `ZIPCODE` values across supported languages
- **Span alignment stability**:
  - `extract_pii()` and `deidentify()` now strip leading/trailing whitespace before inference so spans remain aligned with `analyze_text()` validation behavior
- **Spanish accent remapping robustness**:
  - Added regression coverage for off-by-one spans combined with accent restoration

## [0.5.7] - 2026-02-18

### Fixed

- **Entity span repair in output formatter**:
  - Added `_fix_entity_spans()` to correct tokenizer end-offset truncation and trim whitespace around predicted spans
  - Integrated span repair into output formatting before grouping
- **Regression coverage**:
  - Added dedicated tests for off-by-one span fixes, whitespace trimming, and boundary handling
- **Documentation notebook refresh**:
  - Updated multilingual PII notebook examples to reflect span-fix behavior

## [0.5.6] - 2026-02-18

### Added

- **Spanish PII Detection & De-identification**: Full Spanish language support for PII extraction
  - `extract_pii()` and `deidentify()` now accept `lang="es"` for Spanish clinical text
  - Automatic model selection for Spanish — correct language-specific model chosen when `lang="es"`
  - 7 new Spanish-specific regex patterns for dates, phone numbers, addresses, postal codes, and national IDs
  - Spanish date format support with unique "de" connector (e.g., "15 de enero de 2020")

- **Spanish National ID Validators**: DNI and NIE document validation with checksum verification
  - `validate_spanish_dni()` — Spanish DNI 8-digit + check letter (mod-23 lookup table)
  - `validate_spanish_nie()` — Spanish NIE with X/Y/Z prefix conversion and DNI algorithm

- **2 New English Base Model Architectures**: Expanded PII model coverage
  - `pii_biomed_bert_full` — BiomedBERTFull-Base-110M for comprehensive biomedical PII detection
  - `pii_lite_clinical_u` — LiteClinicalU-Small-66M for universal lightweight PII detection
  - Both architectures auto-generate variants for all 5 supported languages

- **Expanded Model Registry**: 35 Spanish PII models + 8 new models across existing languages
  - Total PII models expanded from 133 to 176+ (36 English + 35 x 4 languages)
  - `get_pii_models_by_language("es")` returns all 35 Spanish models
  - `get_default_pii_model("es")` returns the recommended Spanish default model

- **Accent Normalization**: Transparent accent stripping for models trained on accent-free text
  - `normalize_accents` parameter on `extract_pii()` and `deidentify()` (auto-enabled for Spanish)
  - Strips diacritical marks before model inference, maps entity positions back to original accented text
  - `_strip_accents()` helper preserves character count via NFC/NFD normalization
  - Can be explicitly enabled (`normalize_accents=True`) or disabled (`normalize_accents=False`) for any language

- **Spanish Locale Data**: Culturally appropriate synthetic data for the `replace` method
  - Spanish fake names, emails, phone numbers (+34), addresses, and IDs (DNI/NIE)
  - Spanish month names for date parsing and formatting
  - European DD/MM/YYYY date handling for Spanish

- **Testing**: Comprehensive Spanish PII test coverage
  - Spanish DNI validator tests (6 tests) and NIE validator tests (6 tests)
  - Spanish pattern matching tests for dates, phones, DNI, NIE
  - Spanish model registry tests: count, naming, mirror structure
  - Updated existing tests: fixed `"es"` to `"ja"` in unsupported language assertions

### Changed

- `_LANGUAGE_CONFIG` in model registry now includes `"es": {"name": "Spanish", "prefix": "Spanish-"}`
- French, German, and Italian model counts updated from 33 to 35 per language (2 new base architectures)
- `SUPPORTED_LANGUAGES` expanded to include `"es"`
- Date handling functions (`_shift_date`, `_shift_date_basic`, `_format_date_like_original`) now support Spanish

## [0.5.5] - 2026-02-11

### Added

- **Multilingual PII Detection & De-identification**: Language-aware PII extraction for clinical text
  - `extract_pii()` and `deidentify()` now accept a `lang` parameter (ISO 639-1: `en`, `fr`, `de`, `it`)
  - Automatic model selection — correct language-specific model chosen when `lang` is specified
  - Language-specific regex patterns for dates, phone numbers, addresses, postal codes, and national IDs
  - 18 new regex patterns (6 per language) for French, German, and Italian

- **National ID Validators**: Country-specific document validation with checksum verification
  - `validate_french_nir()` — French NIR/INSEE 15-digit social security numbers (mod-97 checksum)
  - `validate_german_steuer_id()` — German 11-digit tax identification numbers (digit-frequency rules)
  - `validate_italian_codice_fiscale()` — Italian 16-character alphanumeric fiscal codes

- **Locale-Aware Date Handling**: Language-appropriate date parsing and formatting
  - European day-first parsing for `fr`/`de`/`it` (DD/MM/YYYY, DD.MM.YYYY)
  - US month-first parsing for `en` (MM/DD/YYYY)
  - Localized month names preserved during date shifting

- **Culturally Appropriate De-identification**: Language-specific synthetic data for the `replace` method
  - Fake names, emails, phone numbers, addresses, and IDs per locale
  - `LANGUAGE_FAKE_DATA` dictionary for English, French, German, and Italian

- **Expanded Model Registry**: Multilingual model generation across all PII architectures
  - ~99 new multilingual PII models (33 architectures x 3 new languages)
  - Total PII models expanded from 33 to 132+
  - `get_pii_models_by_language()` — returns all PII models for a given language
  - `get_default_pii_model()` — returns the recommended default model for a language

- **New Module**: `openmed/core/pii_i18n.py` — Internationalization module
  - `SUPPORTED_LANGUAGES`, `DEFAULT_PII_MODELS`, `LANGUAGE_PII_PATTERNS` constants
  - `get_patterns_for_language()` — returns combined English + language-specific regex patterns
  - `LANGUAGE_MONTH_NAMES` dictionary with month names in all 4 languages

- **Documentation**
  - New [Multilingual PII Detection Guide](examples/notebooks/Multilingual_PII_Detection_Guide.ipynb) notebook
    - Cross-language comparison, batch processing, and custom model selection
    - Examples for French, German, and Italian clinical notes
    - All de-identification methods with multilingual fake data

- **Testing**
  - `test_pii_i18n.py` — unit tests for the i18n module (373 lines)
  - `test_model_registry_multilingual.py` — unit tests for multilingual model generation (202 lines)
  - Updated `test_pii.py` and `test_pii_entity_merger.py` with multilingual test cases

### Changed

- `_redact_entity()` and `_generate_fake_pii()` now propagate `lang` parameter for language-appropriate replacements
- `normalize_label()` handles national ID variants (`nir`, `insee`, `steuer_id`, `codice_fiscale`) and postal code variants (`postcode`, `zipcode`, `postal_code`)
- Label specificity hierarchy expanded with `national_id` sub-types for cross-language entity resolution
- `CATEGORIES["Privacy"]` dynamically includes all PII model keys (English + multilingual)
- Updated `__init__.py` exports with multilingual PII support functions

## [0.5.1] - 2026-01-14

### Added

- **Context-Aware PII Scoring**: Presidio-inspired confidence scoring system
  - `PIIPattern` dataclass extended with `base_score`, `context_words`, `context_boost`, and `validator` fields
  - Context detection via `find_context_words()` - boosts confidence when keywords like "SSN:", "DOB:", "NPI:" appear near detected entities
  - Checksum validation functions: `validate_ssn()`, `validate_luhn()` (credit cards), `validate_npi()`, `validate_phone_us()`
  - Invalid matches (e.g., SSN starting with 000 or 666) get reduced confidence scores
  - Combined model + pattern scoring (60/40 weighted average) for optimal accuracy
  - Low base scores prevent false positives; context words confirm true PHI

- **Website Updates**
  - New "Clinical Text De-Identification" section on landing page
  - Key stats row: 18+ PHI types, 100% local processing, $0 API fees, Apache-2.0
  - Six feature cards: Context-Aware Detection, Checksum Validation, Smart Merging, Zero Data Movement, Flexible Redaction, HIPAA Safe Harbor
  - Syntax-highlighted code example with correct API usage
  - CTA buttons linking to documentation and HuggingFace models

### Changed

- Updated default PII detection model name to `OpenMed-PII-SuperClinical-Small-44M-v1`
- `merge_entities_with_semantic_units()` now supports context-aware pattern scoring

### Fixed

- MkDocs navigation: Added `medical-tokenizer.md` and `pii-smart-merging.md` to nav structure
- Broken link in `cli.md` to PII notebook (now links to GitHub)
- Broken links in `pii-smart-merging.md` to non-existent documentation pages
- Website code example now uses correct API (`entity.text`, `entity.label`, `entity.confidence`)

## [0.5.0] - 2026-01-13

### Added

- **PII Detection & De-identification**: HIPAA-compliant PII extraction and de-identification
  - `extract_pii()` function for detecting PII entities in clinical text
  - `deidentify()` function with 5 de-identification methods:
    - `mask`: Replace with placeholders (`[NAME]`, `[DATE]`, etc.)
    - `remove`: Complete removal of PII entities
    - `replace`: Replace with synthetic data
    - `hash`: Cryptographic hashing for record linking
    - `shift_dates`: Shift dates while preserving temporal relationships
  - `reidentify()` function for reversing de-identification with stored mappings
  - Support for all 18 HIPAA Safe Harbor identifiers
  - Configurable confidence thresholds for precision/recall control
  - Batch processing support for PII extraction and de-identification
  - `PIIEntity` and `DeidentificationResult` dataclasses

- **Smart Entity Merging**: Advanced post-processing to fix tokenization fragmentation
  - Regex-based semantic unit detection with 20+ PII patterns
  - Automatic merging of fragmented entities (e.g., dates split as "01" + "/15/1970" → "01/15/1970")
  - Dominant label selection with confidence-based tie-breaking
  - Label specificity hierarchy (e.g., `date_of_birth` > `date`)
  - Support for dates (6 formats), SSN, phone numbers, emails, URLs, addresses, IP addresses, MAC addresses, ZIPs, credit cards
  - Custom pattern support via `PIIPattern` class
  - Enabled by default with `use_smart_merging=True` parameter
  - Public API exports: `merge_entities_with_semantic_units()`, `find_semantic_units()`, `calculate_dominant_label()`, `PII_PATTERNS`
  - Minimal performance overhead (~5-10%)

- **PII CLI Commands**: Comprehensive command-line interface for PII operations
  - `openmed pii extract`: Extract PII entities from text or files
  - `openmed pii deidentify`: De-identify text or files with method selection
  - `openmed pii batch-extract`: Batch PII extraction from directories
  - `openmed pii batch-deidentify`: Batch de-identification with method selection
  - All commands support confidence thresholds, smart merging, and output formatting
  - Date shifting parameter (`--date-shift-days`) for temporal preservation

- **PII TUI Mode**: Interactive PII detection in the terminal interface
  - Visual PII entity highlighting with color coding
  - Real-time de-identification preview
  - Model selection for PII detection models

- **PII Model Registry**: Added PII detection models
  - `pii_detection_superclinical` (434M parameters)
  - Covers 18+ PII entity types (names, dates, SSN, phone, email, addresses, medical records, etc.)

- **Comprehensive Documentation**
  - [PII Detection & Smart Merging Guide](docs/pii-smart-merging.md) (452 lines)
    - Algorithm explanation and implementation details
    - Complete API reference with examples
    - Supported PII patterns catalog
    - Performance characteristics
    - Troubleshooting guide
  - [Complete PII Jupyter Notebook](examples/notebooks/PII_Detection_Complete_Guide.ipynb) (48 cells)
    - Step-by-step tutorial covering all PII functionality
    - Before/after smart merging comparisons
    - All 5 de-identification methods demonstrated
    - Re-identification workflows
    - Batch processing examples
    - Confidence thresholding guidelines
    - Custom PII patterns
    - Clinical use cases (discharge summaries, research datasets, HIPAA compliance)
    - HTML visualization examples
    - CLI usage reference
    - Best practices and security considerations
  - [Notebooks README](examples/notebooks/README.md)
    - Navigation guide for all notebooks
    - Learning paths for different user types
    - Quick reference table
  - Updated README.md with PII capabilities
  - Updated CLI documentation with PII commands
  - Updated feature map and documentation index

- **Testing**
  - Comprehensive PII extraction and de-identification test suite
  - Smart entity merging validation tests
  - All 5 de-identification methods tested
  - Complex clinical note integration tests

### Changed

- Default PII extraction behavior now uses smart entity merging (`use_smart_merging=True`)
- Enhanced model registry with PII detection category

## [0.4.0] - 2025-12-29

### Added

- **Interactive TUI (Terminal User Interface)**: Full-featured terminal workbench for clinical NER analysis
  - Rich text input with multi-line support
  - Color-coded entity highlighting in annotated view
  - Entity table with confidence bars sorted by score
  - Model switcher modal (F2) for switching between models
  - Configuration panel (F3) for adjusting threshold and settings
  - Profile switcher (F4) for quick dev/prod/test/fast presets
  - Analysis history (F5) with recall and deletion
  - Export results (F6) to JSON, CSV, or clipboard
  - File navigation (Ctrl+O) for loading text files
  - Status bar showing model, profile, threshold, and inference time
  - CLI command: `openmed tui`

- **TUI Documentation**: Comprehensive guide at `docs/tui.md`
  - Interface overview with ASCII preview
  - Keyboard shortcuts reference
  - Profile presets documentation
  - Export format examples
  - Python API usage

- **Website Updates**
  - New Python Toolkit section showcasing TUI, CLI, batch processing, and profiles
  - Interactive TUI preview with color-coded entities
  - CLI and TUI tabs in hero code block
  - Updated software version metadata

### Changed

- Updated mkdocs navigation to include TUI documentation

## [0.3.0] - 2025-12-26

### Added

- **Batch Processing**: Process multiple texts or files in a single operation
  - `BatchProcessor` class for configurable batch operations
  - `BatchItem`, `BatchItemResult`, `BatchResult` dataclasses
  - `process_batch()` convenience function
  - File discovery with glob patterns and recursive search
  - Progress callbacks for monitoring long-running jobs
  - Configurable error handling (fail-fast or continue)
  - CLI `batch` command with full feature support

- **Configuration Profiles**: Named configuration presets for different environments
  - Built-in profiles: `dev`, `prod`, `test`, `fast`
  - `OpenMedConfig.from_profile()` and `with_profile()` methods
  - `list_profiles()`, `get_profile()`, `save_profile()`, `delete_profile()` functions
  - Custom profile persistence to disk
  - CLI commands: `config profiles`, `profile-show`, `profile-use`, `profile-save`, `profile-delete`
  - `--profile` flag for `config show` command

- **Performance Profiling**: Built-in timing and metrics utilities
  - `Timer` context manager for measuring code blocks
  - `Profiler` class for tracking metrics across multiple runs
  - `@profile` decorator for easy function profiling
  - `ProfilingMetrics` dataclass for structured timing data
  - Support for nested profiling and statistical aggregation

- **Documentation**
  - New [Batch Processing](./docs/batch-processing.md) guide
  - New [Configuration Profiles](./docs/profiles.md) guide
  - New [Performance Profiling](./docs/profiling.md) guide
  - Updated CLI documentation with new commands
  - Updated feature map and documentation index

- **Testing**
  - 89 new unit tests for batch, profiles, and profiling modules
  - Total test count: 218 passing tests

## [0.2.2] - 2024-12-20

### Added

- Medical-aware tokenizer with customizable exceptions
- CLI `--use-medical-tokenizer` and `--medical-tokenizer-exceptions` flags

### Fixed

- Token boundary issues with medical terminology

## [0.2.1] - 2024-12-18

### Added

- GLiNER2 support for zero-shot NER
- Enhanced model registry with GLiNER2 family

## [0.2.0] - 2024-12-15

### Added

- Typer-based CLI interface (`openmed` command)
- `analyze` command for single text analysis
- `models list` and `models info` commands
- `config show` and `config set` commands
- Rich terminal output formatting

### Changed

- Migrated CLI from argparse to Typer

## [0.1.10] - 2024-12-10

### Added

- Initial public release
- Core NER pipeline with HuggingFace integration
- Model registry with curated biomedical models
- `analyze_text()` one-call inference API
- Advanced NER post-processing (grouping, filtering)
- Multiple output formats (dict, JSON, HTML, CSV)
- YAML/ENV configuration via `OpenMedConfig`
- Zero-shot toolkit with GLiNER support

[2.3.0]: https://github.com/maziyarpanahi/openmed/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/maziyarpanahi/openmed/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/maziyarpanahi/openmed/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/maziyarpanahi/openmed/releases/tag/v2.0.0
[1.9.1]: https://github.com/maziyarpanahi/openmed/compare/v1.9.0...v1.9.1
[1.9.0]: https://github.com/maziyarpanahi/openmed/compare/v1.8.1...v1.9.0
[1.8.1]: https://github.com/maziyarpanahi/openmed/compare/v1.8.0...v1.8.1
[1.8.0]: https://github.com/maziyarpanahi/openmed/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/maziyarpanahi/openmed/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/maziyarpanahi/openmed/compare/v1.5.5...v1.6.0
[0.6.1]: https://github.com/OpenMed/openmed/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/OpenMed/openmed/compare/v0.5.8...v0.6.0
[0.5.8]: https://github.com/OpenMed/openmed/compare/v0.5.7...v0.5.8
[0.5.7]: https://github.com/OpenMed/openmed/compare/v0.5.6...v0.5.7
[0.5.6]: https://github.com/OpenMed/openmed/compare/v0.5.5...v0.5.6
[0.5.5]: https://github.com/OpenMed/openmed/compare/v0.5.1...v0.5.5
[0.5.1]: https://github.com/OpenMed/openmed/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/OpenMed/openmed/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/OpenMed/openmed/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/OpenMed/openmed/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/OpenMed/openmed/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/OpenMed/openmed/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/OpenMed/openmed/compare/v0.1.10...v0.2.0
[0.1.10]: https://github.com/OpenMed/openmed/releases/tag/v0.1.10
