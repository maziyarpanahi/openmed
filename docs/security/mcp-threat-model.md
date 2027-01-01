# MCP clinical gateway threat model and deployment guide

This document describes the security boundaries of OpenMed's two MCP servers:
the PHI-capable `openmed-mcp` gateway and the PHI-free `openmed-med-codes`
server. It is a design and deployment aid, not a substitute for a local risk
assessment, an identity-provider review, or clinical governance.

## Security objectives

The gateway treats every MCP document, resource, prompt, and tool argument as
untrusted input. Authorization is decided separately from prompt-injection
screening. A token is accepted only when its resource indicator and audience
identify this exact MCP resource and its scopes authorize the selected tool.
Inbound MCP bearer credentials are never forwarded to terminology, FHIR,
model, or other upstream services.

The gateway also keeps credentials and raw tool payloads out of errors and
logs. Operational evidence is limited to request identifiers, route/status
metadata, bounded timing, authorization decision codes, token key identifiers
when intentionally provided by the deployment, and hashes or offsets produced
by an approved audit workflow.

## Trust boundaries and threats

| Boundary | Assumption | Main threats | Required control |
| --- | --- | --- | --- |
| Local stdio client to process | The operator controls both ends | Malformed JSON, oversized arguments, prompt injection | Registry schema validation, payload bounds, untrusted-content policy |
| Remote MCP client to gateway | The network and client are untrusted | Token substitution, wrong audience, missing scope, replay, credential leakage | HTTPS, protected-resource metadata, RFC 8707 binding, per-tool scopes, safe errors |
| Gateway to an upstream service | The upstream is a separate trust domain | Bearer-token passthrough, PHI or tool-payload leakage | Allowlisted headers, separate upstream credentials, no inbound token forwarding |
| Authorization server to gateway | Metadata and tokens are independently operated | Downgrade, issuer mix-up, weak OAuth client | HTTPS metadata, issuer/resource equality, S256 PKCE, exact redirect URI checks |
| Network to the PHI-capable gateway | Anything beyond loopback is untrusted | Direct exposure of PHI-capable tools | Non-loopback binds refused at startup; stdio-only container and manifest |
| Hosted agent to the med-codes server | The client and network may be untrusted; the server holds no PHI | Patient text sent as a term or code, PHI-capable code loaded into the server, restricted vocabularies exposed | `phi_free`-only registry, input refusals, import isolation, restricted-system refusal |

Prompt-injection detection is a defense-in-depth signal. It does not grant
access, override a scope decision, or make a state-changing tool safe by
itself.

## Local stdio mode

Stdio is the default and stays offline after model assets are available. Do not
set the MCP authorization environment variables for a local stdio process.
The process still applies registered JSON schemas, bounded payloads, and the
untrusted-content policy. A local operator controls the process boundary, so
state-changing tools are permitted only inside that local process.

Example:

```bash
openmed-mcp --transport stdio
```

Do not put access tokens, client secrets, or document text in command-line
arguments, environment snapshots, shell history, or diagnostic output.

## Authenticated remote mode

Remote mode is opt-in. Configure a resource URL representing the exact MCP
endpoint and an authorization-server issuer. Non-local URLs must use HTTPS;
HTTP is available only when `OPENMED_MCP_ALLOW_INSECURE_LOCALHOST=true` is
explicitly set for a loopback development test.

```bash
export OPENMED_MCP_AUTH_ENABLED=true
export OPENMED_MCP_RESOURCE_URL=https://mcp.example.test/mcp
export OPENMED_MCP_AUTHORIZATION_SERVER_URL=https://login.example.test
export OPENMED_MCP_REQUIRED_SCOPES=mcp:read
openmed-mcp --transport streamable-http --host 127.0.0.1 --port 8081
```

These `OPENMED_MCP_*` gateway settings are loaded and validated with the
service settings (`openmed.service.settings.ServiceSettings`, `security`
section), so `openmed config service-check` reports an invalid one and the
server refuses to start with a value-free `ServiceSettingsError`. To build the
gateway from settings you loaded yourself, pass
`authorization_config=MCPAuthorizationConfig.from_settings(settings)` to
`create_mcp_server`.

The PHI-capable server refuses any non-loopback bind at startup. Terminate TLS
and authenticate in a reverse proxy on the same host or network namespace, and
forward to the loopback listener.

The authorization server must publish RFC 8414 metadata with S256 PKCE
support. The protected resource must publish RFC 9728 metadata that names the
same resource URL and the authorization server issuer. Authorization-code
requests include the RFC 8707 `resource` parameter and an S256 code challenge.

The global scope is a server-level grant. The policy also requires the
per-tool scope `mcp:tool:<tool-name>` unless an embedding application supplies
an explicit per-tool scope map. The state-changing tools additionally require
the configured state-change scope (default `mcp:state:write`).

Remote mode must use a verified token resolver or an identity-provider-backed
MCP provider. An opaque inbound bearer string is never trusted merely because
it is present. Tokens must have an exact `resource` claim or an exact `aud`
claim for the configured MCP resource; a token for another resource is
rejected. Scope checks are exact, with only explicitly configured namespace
wildcards supported.

## PHI-free med-codes boundary {#med-codes-boundary}

OpenMed splits its MCP surface along one boundary: patient text goes only to
`openmed-mcp`, which stays local, and code lookups go to `openmed-med-codes`,
which may serve hosted agents. The two servers are separate console scripts
with separate tool registries, and nothing on the med-codes side can reach the
PHI-capable side.

The med-codes side of the boundary holds because:

- **Only PHI-free tools.** The med-codes registry accepts a tool only if it is
  declared `phi_free`, read-only, non-destructive and closed-world; anything
  else fails registration. Listed tools carry that data class in their
  metadata.
- **Patient-like input is refused.** Codes must match their system's format.
  Terms are capped at 120 characters and 12 words, must be one line, may not
  hold a number of six or more digits, and are refused when the deterministic
  safety sweep finds a structured identifier. Refusals carry codes, argument
  names and identifier categories, never the input, and the server logs no
  tool arguments or client-chosen tool names.
- **Import isolation.** Importing or running med-codes never loads
  `openmed.mcp.server`, `openmed.mcp.tool_registry`, `openmed.core.pii`,
  `openmed.clinical`, `openmed.service.privacy_gateway`, `openmed.agent`, or a
  model runtime.
- **No restricted vocabularies.** Code systems come only from release files the
  operator supplies and the bundled CC0 crosswalks. SNOMED CT, CPT and UMLS are
  refused through the same restricted-system table clinical grounding uses.
- **`openmed-mcp` stays local.** It refuses non-loopback binds, its container
  speaks stdio only, and its registry manifest declares stdio only.

These tests hold the boundary:

| Test | What it proves |
| --- | --- |
| `tests/unit/mcp/test_med_codes_server.py` | Only `phi_free` tools are listed; malformed codes, over-long terms, multi-line terms and identifiers are refused before any lookup; refusals and logs never contain the input; restricted systems are refused |
| `tests/unit/mcp/test_med_codes_isolation.py` | A clean interpreter that imports or serves med-codes loads no PHI-capable module; a static scan catches lazy imports; a `phi_capable` spec cannot register |
| `tests/unit/mcp/test_mcp_local_bind.py` | `openmed-mcp` refuses every non-loopback host from the CLI, the environment and Python |
| `tests/unit/mcp/test_mcp_container.py` | The MCP image and Compose services expose no port and run stdio |
| `tests/unit/mcp/test_mcp_manifests.py` | The `openmed-mcp` manifest declares stdio only; the med-codes manifest lists only `phi_free` tools |
| `tests/unit/mcp/test_mcp_docs.py` | No documented snippet binds `openmed-mcp` beyond loopback, and examples use synthetic values |

Residual risks: the deterministic sweep finds structured identifiers, not
person names, so a client can still paste a name into a term; the caps keep
such input short, nothing echoes or logs it, and agents must be told to send
codes and short terms only. Med-codes has no authorization layer of its own.
When it serves other hosts, put an authenticating gateway in front of it if
the vocabulary licenses or your policy require one, and check that each loaded
release may be served that way.

## PHI and credential boundaries

- Keep PHI on the local side of the gateway unless a separately reviewed
  upstream integration explicitly authorizes the transfer.
- Use separate upstream credentials. Never copy the MCP `Authorization`
  header, access token, refresh token, client assertion, or client secret to an
  upstream request.
- Keep token stores in a protected process-owned secret store. Do not commit,
  persist in a general-purpose cache, or include tokens in audit records.
- Do not log tool arguments, document/resource text, request bodies, response
  bodies, authorization headers, or exception strings. Use the structured
  security decision code and a correlation identifier instead.
- Local synthetic fixtures may contain recognizable markers for tests; those
  markers must not be used as production evidence or copied into logs.

## Token rotation and incident evidence

Use short-lived access tokens, rotate refresh tokens, and revoke the affected
credential set after a suspected leak. Rotate signing keys with overlapping
verification windows and remove old keys after all issued tokens expire. A
rotation must not require sending PHI to a cloud service.

For an incident, retain only the minimum evidence needed to reconstruct the
decision: UTC timestamp, request/correlation ID, route, status, safe decision
code, configured resource identifier, token key ID or issuer subject when
approved by policy, and hashes/offsets from a local audit artifact. Never
retain bearer values, client secrets, assertions, raw authorization headers,
or document/tool payloads. Treat a prompt-injection finding as an input event,
not as proof that authorization was bypassed.

## Deployment checklist

- [ ] Stdio is used for local/offline workflows unless remote access is needed.
- [ ] Hosted agents connect only to `openmed-med-codes`; `openmed-mcp` runs
      over stdio or on a loopback address behind an authenticated proxy.
- [ ] Every vocabulary release loaded into a networked med-codes server is
      licensed for that use.
- [ ] Every non-local resource and authorization URL uses HTTPS.
- [ ] Protected-resource metadata and authorization-server metadata agree on
      the resource and issuer.
- [ ] The token verifier validates expiry, exact audience/resource, and every
      selected tool scope.
- [ ] Authorization-code clients require S256 PKCE and exact registered
      redirect URIs.
- [ ] Upstream adapters use an allowlist of headers and independent credentials.
- [ ] State-changing tools require a separate explicit permission scope.
- [ ] Logs, errors, caches, metrics, and audit evidence contain no credentials,
      authorization headers, or raw tool/document payloads.
- [ ] Synthetic offline tests cover wrong audience, missing scope, token
      passthrough, insecure URLs, redirect/PKCE failures, prompt injection,
      payload bounds, and log redaction.
