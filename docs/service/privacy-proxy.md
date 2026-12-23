# Local privacy proxy

OpenMed includes a small OpenAI-compatible chat-completions boundary for
applications that already speak the common message-completion protocol. It
listens locally, redacts text before calling an injected inference transport,
and restores the placeholders only in the local response.

The proxy exposes both `POST /v1/chat/completions` and
`POST /chat/completions`. Both routes require a single
`Content-Type: application/json` header and accept parameters such as
`charset=utf-8`. A missing, repeated, or unsupported content type returns
HTTP 415 with the reason `unsupported_content_type` before the proxy reads
the request body.

Send requests using this JSON shape.

```json
{
  "model": "local-fixture",
  "messages": [
    {"role": "user", "content": "Contact Avery Example at 555-0100."}
  ]
}
```

Create the app with a local transport. The transport receives a copied request
mapping whose text leaves contain deterministic `OPENMED_PHI` placeholders;
the in-memory replacement map is not passed in metadata and is discarded when
the request finishes. To keep placeholders stable across the turns of a chat,
see [Conversation vault](#conversation-vault).

```python
from typing import Any

from openmed.service.privacy_proxy import create_app


def local_transport(payload: dict[str, Any], **_: Any) -> str:
    # Call an on-device model here. `payload` is already redacted.
    return payload["messages"][-1]["content"]


app = create_app(transport=local_transport)
```

Run that application with:

```bash
uvicorn my_proxy:app --host 127.0.0.1 --port 8081
```

Without writing code, describe the proxy in a
[configuration file](#configuration-file) and start it with
[`openmed proxy serve`](#command-line).

The module-level `openmed.service.privacy_proxy.app` is import-safe, but has no
transport configured and therefore rejects completion requests with a
PHI-free `503` response. It never creates a network client. Inject an
explicitly local transport before serving requests.

Set `"stream": true` to receive standard server-sent events. The transport
may return text chunks, OpenAI-style chunk mappings, or a synchronous or
asynchronous iterable of either. Placeholder tokens split across chunks are
buffered until they can be restored; the replacement map itself is never sent
as an event.

## Inbound protections

`create_app` uses the same inbound controls as the REST service. They run in
this order, and the first two read headers only:

1. **Trusted host.** Only `localhost`, `127.0.0.1` and `[::1]` are accepted
   by default, with any port. Any other `Host` header, such as a DNS
   rebinding name, gets `400 bad_request` before the body is read.
2. **Authentication (opt-in).** When enabled, missing, invalid or
   under-scoped credentials get `401` or `403` before the body is read.
   `GET /health` stays open.
3. **Request size.** Bodies over the byte limit get
   `413 request_size_exceeded` before JSON parsing. Chunked bodies are
   counted as they arrive.

After parsing, the proxy checks the message count and the total characters
across every text value it would redact. Both checks run before the extractor
or the transport is called. Streaming responses also have a wall-clock bound.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS` | `localhost,127.0.0.1,[::1]` | Comma-separated `Host` allowlist. `*` is refused. |
| `OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES` | `16777216` (16 MiB) | Largest request body, from 1 byte to 256 MiB. |
| `OPENMED_PRIVACY_PROXY_MAX_MESSAGES` | `256` | Most messages in one request. |
| `OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS` | `1000000` | Most characters across all redacted text values. |
| `OPENMED_PRIVACY_PROXY_MAX_STREAM_SECONDS` | `300` | Longest wall-clock time for one streaming response. |

`create_app` also takes `trusted_hosts`, `operational_limits` (an
`OperationalLimits`), `limits` (a `PrivacyProxyLimits`) and `auth_config` (a
`ServiceAuthConfig`). An argument overrides its setting. An invalid setting
stops app creation with an error that names the setting but never echoes its
value.

Authentication reuses the REST service settings and is off unless
`OPENMED_SERVICE_AUTH_ENABLED=true`. API keys
(`OPENMED_SERVICE_AUTH_API_KEYS`) and JWT bearer tokens
(`OPENMED_SERVICE_AUTH_JWKS` or `OPENMED_SERVICE_AUTH_JWKS_FILE`) work as
described in [REST authentication](../serving/authentication.md). Both
completion routes require the `pii:write` scope, the same scope as
`POST /privacy-gateway/complete`. They require credentials even when
`OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT=false`. To use other scopes, pass an
`auth_config` whose `route_scopes` already lists the two routes.

```bash
OPENMED_SERVICE_AUTH_ENABLED=true \
OPENMED_SERVICE_AUTH_API_KEYS='[{"id": "proxy", "key_hash": "sha256:<sha256-hex-digest>", "scopes": ["pii:write"]}]' \
uvicorn my_proxy:app --host 127.0.0.1 --port 8081
```

When the stream bound passes, the proxy stops reading from the transport and
cancels an asynchronous transport. A synchronous iterator cannot be
interrupted while it blocks, so the bound is checked after each chunk and a
late chunk is dropped. The stream then ends with a `privacy_proxy_timeout`
event and no `[DONE]` marker. The response status is already `200` by then,
so clients must read the error event.

The resolved settings are kept on `app.state.trusted_hosts`,
`app.state.operational_limits` and `app.state.auth`. A deployment check can
read them without sending a request. They hold no raw credentials.

## Configuration file

An operator can describe the proxy in one TOML file, review and diff it, and
validate it before anything starts. The format is
`privacy_proxy_config.schema.json` (`$id`
`https://openmed.life/schemas/privacy_proxy_config.schema.json`), registered
in the schema contract registry as `privacy_proxy_config`. Every key is
optional. This file spells out the defaults for a loopback-only proxy:

```toml
# proxy.toml
schema_version = 1

[listen]
host = "127.0.0.1"
port = 8787

[api]
shapes = ["openai_chat_completions"]

[redaction]
model = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
confidence_floor = 0.0

[policy]
name = "strict"
min_confidence = 0.85
disallowed_entity_categories = []

[limits]
max_request_bytes = 16777216
max_messages = 256
max_text_chars = 1000000
max_stream_seconds = 300

[conversation_vault]
enabled = false
```

| Table | Keys | Notes |
| --- | --- | --- |
| `listen` | `host` (`127.0.0.1`), `port` (`8787`), `trusted_hosts` | Omitting `host` binds loopback. `trusted_hosts` replaces `OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS`; `*` is refused. |
| `api` | `shapes` (`["openai_chat_completions"]`) | `anthropic_messages` names the Messages API routes where the build serves them. Routes of shapes left out are removed; a listed shape this build does not serve is refused. |
| `redaction` | `model`, `confidence_floor` (`0.0`) | The confidence floor is passed to the detector. |
| `policy` | `name` (`strict`), `min_confidence` (`0.85`), `disallowed_entity_categories` (`[]`) | A span under `min_confidence` or in a disallowed category blocks the request before any transport call. |
| `limits` | `max_request_bytes`, `max_messages`, `max_text_chars`, `max_stream_seconds` | Same bounds and defaults as the `OPENMED_PRIVACY_PROXY_*` settings above. |
| `auth` | `enabled` (`false`), `deny_by_default` (`true`), `api_keys_file`, `jwks_file`, `jwt_issuer`, `jwt_audiences` | Present, it replaces the `OPENMED_SERVICE_AUTH_*` settings for the proxy. Enabled auth needs at least one credential file. |
| `conversation_vault` | `enabled` (`false`), `ttl_seconds` (`3600`), `max_conversations` (`1024`), `max_entries` (`4096`), `store` (`memory`), `path`, `key_file` | Opt-in placeholder stability across conversation turns; see [Conversation vault](#conversation-vault). `store = "file"` requires `path` and `key_file`. |
| `routes` | `table` | Route-table file for the model router. |

A value in the file overrides the matching environment setting, which
overrides the default. Each value goes through the same validator as its
environment setting, so the bounds above apply unchanged.

Secrets are accepted only as file references. Credential files such as
`api_keys_file` hold the same JSON as `OPENMED_SERVICE_AUTH_API_KEYS` and are
read with the shared secret-file rules: bounded size, UTF-8, and no access
for other users under the production profile. Relative paths resolve against
the directory of the configuration file.

```toml
[auth]
enabled = true
api_keys_file = "secrets/proxy-api-keys.json"
```

A key that names a credential (`api_key`, `token`, `password`, `secret` and
similar) with an inline value is refused with `inline_secret` at its JSON
pointer, for example `/auth/api_key`.

Load the file in Python and pass it to `create_app`:

```python
from openmed.service.privacy_proxy import create_app
from openmed.service.privacy_proxy.settings import load_privacy_proxy_config

config = load_privacy_proxy_config("proxy.toml")
app = create_app(transport=local_transport, **config.create_app_kwargs())
```

`load_privacy_proxy_config` reads at most 1 MiB, parses and validates the
file and builds the settings. Credential files are opened only by
`create_app_kwargs()` (or `resolve_auth_config()`). `config.to_dict()` returns
the value-free effective configuration: file references appear as path
digests, credentials are never read, and `sources` shows whether each
environment-backed value came from the file, the environment or the default.

Invalid files raise `PrivacyProxyConfigError`. Its `findings` list a JSON
pointer and a fixed code for every problem; messages never echo a value, a
path or file content.

| Code | Meaning |
| --- | --- |
| `config_file_unreadable`, `config_file_too_large`, `config_not_utf8`, `invalid_toml` | The file cannot be read or parsed. `invalid_toml` carries the line number. |
| `unknown_key` | A key the schema does not define, at its own pointer. |
| `inline_secret` | A credential given as a value instead of a file reference. |
| `missing_required` | A key required by another key, such as `key_file` for `store = "file"`. |
| `invalid_type`, `invalid_format`, `invalid_items`, `out_of_range`, `not_allowed`, `non_finite_number`, `invalid_value` | A value of the wrong type, shape or range. |
| `unsupported_schema_version` | `schema_version` is not `1`. |
| `auth_credentials_required`, `auth_credentials_empty` | Enabled auth names no credential file, or the files hold no credential. |
| `credential_file_invalid`, `secret_file_*` | A credential file is not valid JSON or breaks the secret-file rules. |
| `environment_setting_invalid` | An `OPENMED_*` setting used as the fallback for an omitted key is invalid. |
| `non_loopback_bind_requires_auth` | `listen.host` is not loopback-only and authentication is off (reported by `openmed proxy`). |
| `api_shape_unavailable` | A shape in `api.shapes` is not served by this build (reported by `openmed proxy`). |
| `app_configuration_invalid` | The app refused the resolved settings (reported by `openmed proxy`). |

## Command line

`openmed proxy` runs the proxy from a configuration file. Both commands need
the `service` extra (`pip install "openmed[service]"`); without it they exit 2
with `service_extra_missing`.

```bash
openmed proxy check --config proxy.toml --json
openmed proxy serve --config proxy.toml
```

`openmed proxy check` validates the file, reads the credential files and
builds the app without opening a socket. It prints the value-free effective
configuration: the listener and whether it is loopback-only, the enabled API
shapes and served routes, credential counts, path digests, and whether an
upstream transport is configured. It exits 0 when the proxy can start and 1
with the findings when it cannot. With `--json` the findings sit in
`data.findings` and the envelope carries `"outcome": "check_failed"`.

`openmed proxy serve` runs the same checks, then serves the app with Uvicorn
on `listen.host` and `listen.port` (`127.0.0.1:8787` by default). A refused
file exits 2 before anything binds. The listener has these safeguards:

- A host that is not loopback-only (`0.0.0.0`, `::`, a routable address or
  any name other than `localhost`) is refused with
  `non_loopback_bind_requires_auth` unless authentication is enabled, in the
  `[auth]` table or through `OPENMED_SERVICE_AUTH_ENABLED` when the file has
  no `[auth]` table.
- Access logs use the structured, value-free formatter of the REST launcher,
  and the `server` header is off.
- Connection bounds come from `OPENMED_SERVICE_LIMIT_CONCURRENCY`,
  `OPENMED_SERVICE_TIMEOUT_KEEP_ALIVE` and
  `OPENMED_SERVICE_TIMEOUT_GRACEFUL_SHUTDOWN`, as for the REST service.

The configuration file does not configure an upstream transport yet, so
completion requests from `openmed proxy serve` fail closed with
`503 privacy_proxy_not_configured` and no network call. `GET /health` reports
`"transport_configured": false`. Use `create_app(transport=...)` with
`config.create_app_kwargs()` to serve with a local transport today.

Keys that validate but that this build does not act on produce warnings,
not failures. `check` lists them under `warnings`, and `serve` writes them to
standard error as `privacy proxy warning <pointer>: <code>`:

| Warning | Meaning |
| --- | --- |
| `route_table_not_enforced` | `routes.table` is set, but this build does not route through the model router yet. |

`check` also reports `conversation_vault` with `enabled`, the `store` and the
number of live conversations and sealed entries.

## Conversation vault

Placeholders are request-scoped by default: the same name gets a new
placeholder in every turn, so the upstream model cannot tell it is one person,
and a placeholder it repeats from an earlier turn is rejected as unknown. The
opt-in conversation vault keeps one placeholder per identifier for the life of
a conversation:

```toml
[conversation_vault]
enabled = true
ttl_seconds = 3600
```

A client opts a request in with the `x-openmed-conversation-id` header. The
id is 1 to 128 characters from `A-Z a-z 0-9 . _ : -` and starts with a letter
or digit; anything else is refused with `400 conversation_id_invalid`. Use an
opaque id such as a random UUID, never a patient or account identifier.
Requests without the header keep request-scoped placeholders. With the vault
disabled, the header is refused with `400 conversation_vault_disabled`.

Within a conversation:

- The same identifier, matched by its detected category and exact text, gets
  the same placeholder in every turn.
- The response restoration map holds every placeholder issued in the
  conversation, so a placeholder the model repeats from an earlier turn is
  restored. Placeholders never issued in that conversation, including
  another conversation's, are still rejected with `unknown_placeholder`.
- The conversation expires `ttl_seconds` after its last turn. After that, its
  placeholders are rejected, and a new turn with the same id starts a fresh
  conversation that never reuses an old placeholder.
- `DELETE /v1/openmed/conversations/{conversation_id}` clears it at once and
  answers `204`, whether or not the conversation existed. With
  authentication enabled it needs the `pii:write` scope, like the completion
  routes.
- At `max_entries` identifiers, a turn with a new identifier is refused with
  `413 conversation_vault_full` before any transport call; known identifiers
  keep working. At `max_conversations`, the least recently used conversation
  is dropped.

The vault never stores the conversation id or an identifier in the clear. It
keys conversations by an HMAC of the id and identifiers by an HMAC of their
category and text. Original values are sealed with the scheme of
`EncryptedMappingVault`, an HMAC-SHA256 keystream with an HMAC-SHA256 tag
over the ciphertext and its conversation and placeholder. They stay sealed in
memory and are opened only to build one request's restoration map. The memory
store uses a random per-process key, so a restart forgets every conversation.

The file store keeps conversations across restarts:

```toml
[conversation_vault]
enabled = true
store = "file"
path = "state/conversation-vault.json"
key_file = "secrets/conversation-vault.key"
```

The key file must hold at least 32 bytes, for example the output of
`python -c "import secrets; print(secrets.token_urlsafe(48))"`. It is read
with the same secret-file rules as the credential files, so the production
profile refuses a key file that other users can read. The vault file holds
only HMAC keys, placeholders, expiry times and sealed values. It is rewritten
atomically with owner-only permissions when a turn changes it, and expired
conversations are dropped from it. `openmed proxy check` opens the file and
checks every sealed entry against the key. A wrong key or a modified file is
refused with `conversation_vault_integrity` at `/conversation_vault/path`, and
a short key with `conversation_vault_key_too_short` at
`/conversation_vault/key_file`. A turn whose vault write fails is refused with
`502 conversation_vault_write_failed` before any transport call.

## Container image

`Dockerfile.proxy` builds an image that runs `openmed proxy serve`. It sits on
a digest-pinned `python:3.11-slim` base and installs
`openmed[onnx-runtime,service]`, so redaction runs on ONNX Runtime on the CPU
and no Torch is installed. The image runs as the non-root UID/GID `65532`,
listens on port `8787` and defines a `HEALTHCHECK` against `GET /health`. It
contains no model weights and no configuration. The registry image is
published by maintainers; until then, build it from a checkout:

```bash
docker build -f Dockerfile.proxy -t openmed-proxy:local .
```

The proxy inside the container must listen on `0.0.0.0` to be reachable
through the published port. That makes it a non-loopback listener, so the
configuration must enable authentication or `openmed proxy serve` exits 2
before binding. Keep `listen.port = 8787`, because the health check probes
that port, and change the host side of `-p` instead. Because the image has no
Torch, `redaction.model` must name a model with an ONNX export:

```toml
[listen]
host = "0.0.0.0"
port = 8787

[redaction]
model = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android"

[auth]
enabled = true
api_keys_file = "secrets/proxy-api-keys.json"
```

The image sets `OPENMED_PROFILE=prod`, which refuses credential files that
other users can read. Write `secrets/proxy-api-keys.json` with the hashed key
and the `pii:write` scope the completion routes need:

```json
[{"id": "proxy", "key_hash": "sha256:<sha256-hex-digest>", "scopes": ["pii:write"]}]
```

Then let the container user read it and no one else:

```bash
sudo chown 65532:65532 secrets/proxy-api-keys.json
sudo chmod 0400 secrets/proxy-api-keys.json
```

Run the proxy with one command. The host port binds to `127.0.0.1`, so only
this machine can reach it. The root filesystem is read-only, `/tmp` is a
tmpfs, and downloaded models persist in a named cache volume:

```bash
docker run --rm --read-only --tmpfs /tmp \
  -p 127.0.0.1:8787:8787 \
  -v ./proxy.toml:/etc/openmed/proxy.toml:ro \
  -v ./secrets:/etc/openmed/secrets:ro \
  -v openmed-proxy-cache:/home/nonroot/.cache \
  openmed-proxy:local
```

`api_keys_file` is relative to the configuration file, so
`secrets/proxy-api-keys.json` resolves to
`/etc/openmed/secrets/proxy-api-keys.json` inside the container. Check a
configuration with the same mounts before serving it:

```bash
docker run --rm --read-only --tmpfs /tmp \
  -v ./proxy.toml:/etc/openmed/proxy.toml:ro \
  -v ./secrets:/etc/openmed/secrets:ro \
  --entrypoint openmed openmed-proxy:local \
  proxy check --config /etc/openmed/proxy.toml --json
```

Clients send the API key in the `x-api-key` header to
`http://127.0.0.1:8787/v1/chat/completions`. The first completion request
downloads the redaction model into the cache volume. Set `OPENMED_OFFLINE=1`
with `-e` once the cache is warm to keep the container offline. Exposing the
port beyond loopback (for example `-p 8787:8787`) is a deployment decision.
Put the proxy behind TLS and your own network policy first, and list the
public host names in `listen.trusted_hosts`.

The `Container Multi-Arch` workflow builds the image for `linux/amd64` on
pull requests, and also for `linux/arm64` on pushes, without pushing it. The
smoke job checks the user and the absence of Torch. It confirms that an
exposed listener without auth exits 2, that `/health` answers, that a
request without a key gets `401`, and that an authenticated request fails
closed with `503`.

## Error codes

Proxy errors share one envelope:
`{"error": {"code": ..., "message": ..., "details": {"reason": ...}}}`. The
message is fixed, and no error carries message text, placeholders or the
replacement map.

| Status | Code | Reasons |
| --- | --- | --- |
| 400 | `bad_request` | Untrusted `Host` header (shared service envelope) |
| 401 / 403 / 429 | `authentication_required`, `invalid_credentials`, `forbidden`, `auth_rate_limited` | Shared service auth envelope |
| 413 | `request_size_exceeded` | Body over the byte limit (shared operational-limit envelope) |
| 400 | `privacy_proxy_invalid_request` | `invalid_json`, `messages_required`, `invalid_message`, `message_role_required`, `message_content_required`, `model_invalid`, `stream_invalid`, `request_id_invalid`, `conversation_id_invalid`, `conversation_vault_disabled` |
| 413 | `privacy_proxy_limit_exceeded` | `message_count_exceeded`, `text_length_exceeded`, `conversation_vault_full` |
| 400 | `privacy_proxy_redaction_failed` | `redaction_failed`, `outbound_tripwire_detected`, `placeholder_collision` and policy reasons |
| 502 | `privacy_proxy_transport_failed` | `transport_failed`, `transport_not_callable`, `invalid_transport_response` |
| 502 | `privacy_proxy_response_rejected` | `response_rejected`, `duplicate_placeholder`, `mangled_placeholder`, `invalid_stream_chunk` and restoration reasons |
| 502 | `privacy_proxy_error` | `privacy_proxy_error` (unexpected failure), `conversation_vault_write_failed`, `conversation_vault_integrity` |
| 503 | `privacy_proxy_not_configured` | `missing_transport` |
| Stream event | `privacy_proxy_timeout` | `stream_duration_exceeded` |

These checks cover inbound requests only. The transport you inject still
decides where redacted payloads go.

This is a privacy boundary, not a compliance certification or a clinical
decision system. Use synthetic fixtures in development and validate residual
risk for the deployment context.
