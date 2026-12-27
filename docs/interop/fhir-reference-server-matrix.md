# FHIR reference-server compatibility matrix

The `openmed.fhir.reference-server.v1` matrix covers FHIR R4 (`4.0.1`) with
HAPI FHIR, Medplum, and Aidbox. Every run binds one server name to the exact
`CapabilityStatement.software.version` returned by its local container. A
version mismatch, or a statement without `software.version`, fails the
profile; no product release is certified by this document. Re-run the same
profile for each deployed version. The committed matrix and synthetic
resources are in `tests/fixtures/fhir/reference_servers.py`.

FHIR R4 types `software.version` as a plain `string`, so the profile accepts
any declared version of 1 to 64 UTF-8 bytes. It refuses blank values and
values with control, format, or separator characters other than the ASCII
space, such as line breaks, tabs, NUL, terminal escapes, zero-width
characters, and bidirectional overrides, without repeating the value. Results
carry the version in an escaped form: ASCII letters, digits, `.`, `-`, and `_`
stay literal, and every other UTF-8 byte, `%` included, becomes an uppercase
`%XX` escape. For example, `edge:e23f1d9689` is reported as
`edge%3Ae23f1d9689`, while `9.0.0` and `5.2.19-0a67b01` are unchanged. The
escaped form is deterministic and distinct for each version. It uses only
ASCII letters, digits, `.`, `-`, `_`, and `%`, so it carries no whitespace,
quotes, path separators, or HTML and Markdown table syntax.

| Case | Probe | Result boundary |
| --- | --- | --- |
| Read, search, pagination | Two synthetic Patients created with server-assigned IDs, read and `_count=1` search | Pass when both pages return both Patients; otherwise fail |
| CapabilityStatement preflight | R4 Patient create and update declarations | Pass, unsupported, or fail before the write probes |
| Conditional write | Repeat `If-None-Exist` create | Pass for 201 then 200; absent declaration is unsupported |
| ETag conflict | Stale `If-Match` update | Pass for 409, 412, or 428; missing version metadata fails |
| Transaction atomicity | A marked synthetic create plus a stale `If-Match` update of an existing synthetic Patient in one transaction | Pass only when the transaction fails and a search for the marker finds nothing |
| Partial failure | The same two entries in a batch | Pass if the content-free compensation report detects partial failure; absent batch declaration is unsupported |
| Subscription duplicate | Local checkpoint exercise (#2776) | Not probed on the server: needs a caller-provisioned subscription channel; reported unsupported (`dependency_pending`) |
| Token refresh | Replacement credential custody exercise (#2772) | Not probed on the server: needs a caller-provisioned SMART authorization server; reported unsupported (`dependency_pending`) |
| Scope narrowing | Local least-privilege exercise (#3084) | Not probed on the server: needs a caller-provisioned SMART authorization server; reported unsupported (`dependency_pending`) |
| Token revocation | Local custody revocation exercise (#2772) | Not probed on the server: needs a caller-provisioned SMART authorization server; reported unsupported (`dependency_pending`) |

Results use `pass`, `fail`, `expected_variance`, or `unsupported`. The
`expected_variance` classification is reserved for a documented, version-bound
deviation and is never assigned automatically to an unexpected response. This
first matrix has no accepted version-specific variances. A new variance needs
an observed container result and a reviewed expectation change. `unsupported`
means the server did not advertise the interaction or the cross-service
dependency remains outside this probe. These are distinct from a successful
conformance result.

The probe creates every synthetic Patient with the `create` interaction and
keeps the server-assigned ID. It does not rely on update-as-create: Medplum
declares `updateCreate: false` and rejects client-chosen IDs, and HAPI FHIR does
not declare the flag. Each Patient carries only a random `urn:uuid` marker
identifier, which the probe uses to find and delete anything a failed
transaction or batch left behind.

The failing entry in both Bundles is well formed. A Bundle with an unknown
resource type is rejected while the server parses it, which never exercises
rollback or partial failure, so the probe uses a stale conditional update of a
Patient it created earlier in the same run.

## Observed local results

These runs used disposable containers bound to loopback with empty databases
on 2026-12-14. They record what those exact versions did under the stated
configuration; they do not certify a product release.

| Server | Reported version | Configuration | Pass | Unsupported | Fail |
| --- | --- | --- | --- | --- | --- |
| HAPI FHIR | `9.0.0` | `hapiproject/hapi@sha256:08afec00897a5813b165ff2e8b03ca075986493518bd7a279b9f7c0b89de152f`, default in-memory database | Read/search/pagination, preflight, conditional write, ETag conflict, transaction atomicity | Partial failure (the CapabilityStatement declares `transaction` but not `batch`); the four `dependency_pending` cases | None |
| Medplum | `5.2.19-0a67b01` | `medplum/medplum-server@sha256:918735dd5ac9b2fa3fe202bafcc4b4d438a1d8ea66bfa19082b89fc2600d654c` with PostgreSQL 16 and Redis 7; project feature `transaction-bundles` enabled | Read/search/pagination, preflight, conditional write, ETag conflict, transaction atomicity, partial failure | The four `dependency_pending` cases | None |
| Medplum | `5.2.19-0a67b01` | Same image, default project without `transaction-bundles` | As above, except transaction atomicity | The four `dependency_pending` cases | Transaction atomicity |
| Aidbox | Not run | Pending a licensed maintainer run with the [Aidbox configuration](#aidbox-configuration); no license key is bundled or assumed | None | None | None |

Medplum 5.2.19 applies a transaction Bundle entry by entry unless the project
has the `transaction-bundles` feature. Without it, the probe's transaction
returned `200` with a `412` entry and kept the first write, so the run reports
`fail`. Enable that feature before relying on Medplum transactions. The Medplum
run used a bearer token issued by the disposable server's own first-boot
administrator; no token or credential is stored.

Aidbox stays declared in the matrix so a licensed operator can run the same
profile. Until a maintainer run is recorded in the table above, no observed
Aidbox result exists, and a missing run is never read as a pass.

## Aidbox configuration

The Aidbox profile depends on one server setting: run the container with
`BOX_FHIR_COMPLIANT_MODE=true`, which Health Samurai lists among its
[recommended environment variables](https://www.health-samurai.io/docs/aidbox/configuration/recommended-envs).
Without it, `GET /fhir/metadata` returns the Aidbox-native
CapabilityStatement, which also lists internal resource types such as
`ui_history` and `ui_snippet`. Those are not FHIR resource type codes, so the
capability parser treats the whole statement as malformed. The capability
preflight then fails, and the parsing error fails every other case. The parser
stays strict on purpose. It also serves write preflight and server validation,
where a statement with a resource type that is not a well-formed FHIR type
code goes to review instead of being partly trusted, so it does not skip
vendor-internal entries for this probe.

For a run that can be recorded here:

- Bind the published port to loopback only, for example
  `-p 127.0.0.1:8888:8888`, and set `BOX_WEB_BASE_URL` to that same loopback
  origin, because pagination refuses `next` links to another origin.
- Use a new, empty PostgreSQL database that serves only this run, and discard
  it together with the Aidbox container afterwards.
- Supply a development license through the container environment at run time.
  The license key, admin password, client secret, and any bearer token are
  operator secrets: never commit them, paste them into this document, or
  store them in the repository. Record only that a development license was
  used.
- Use an image whose CapabilityStatement populates `software.version`, and
  set `OPENMED_FHIR_REFERENCE_VERSION` to that exact value. A statement
  without it cannot be bound to a version and fails every case.
- If the instance requires authentication, export a bearer token that the
  disposable instance issued as `OPENMED_FHIR_REFERENCE_TOKEN`, as for
  Medplum.

Record the reported `software.version`, the image digest (for example from
`docker image inspect --format '{{index .RepoDigests 0}}' <image>`), the
non-secret configuration, and the per-case outcomes in the
[observed results](#observed-local-results) table. Add a version-specific
`expected_variance` only with such an observed result and a reviewed
expectation change.

## Vendor-reported Aidbox results

The following results were reported by Health Samurai, the Aidbox vendor, on
[issue #5942](https://github.com/maziyarpanahi/openmed/issues/5942) for the
`healthsamurai/aidboxone:edge` image. They were not reproduced by OpenMed
maintainers, so they are not entered in the
[observed results](#observed-local-results) table, add no `expected_variance`,
and do not qualify Aidbox. The report gives `edge:e23f1d9689` as an example of
the `software.version` that image returns, but records no image digest or
exact build for the run. The run used `BOX_FHIR_COMPLIANT_MODE=true` and a
locally relaxed version check, which the escaped version form above replaces.
The vendor also reports that the 2611 release does not populate
`software.version`, so this profile cannot bind that release.

| Case | Vendor-reported outcome |
| --- | --- |
| Read, search, pagination | Pass |
| CapabilityStatement preflight | Pass |
| Conditional write | Pass: `201`, then `200` |
| ETag conflict | Pass: `412` |
| Transaction atomicity | Pass: the transaction was rejected and none of its writes were committed, with no extra Aidbox setting |
| Partial failure | Pass: `201` and `412` entries |
| Subscription duplicate, token refresh, scope narrowing, token revocation | Unsupported (`dependency_pending`), as designed |

## Run the suite

The standard command uses only in-memory synthetic transport and a temporary
local SQLite checkpoint. It does not open a network connection:

```sh
.venv/bin/python -m pytest tests/integration/interop/test_fhir_reference_servers.py -q
```

For an isolated container profile, start a disposable FHIR R4 server using the
vendor's container instructions and publish its FHIR base path on loopback.
Use a fresh database with no patient data. Set the exact version reported by
`GET /metadata`; the runner checks it before any writes. Run each of HAPI FHIR,
Medplum, and Aidbox separately. For example, when a HAPI container is already
listening on port 8080:

```sh
OPENMED_FHIR_REFERENCE_TEST=1 \
OPENMED_FHIR_REFERENCE_SERVER=hapi \
OPENMED_FHIR_REFERENCE_VERSION=9.0.0 \
OPENMED_FHIR_REFERENCE_URL=http://127.0.0.1:8080/fhir \
.venv/bin/python -m pytest tests/integration/interop/test_fhir_reference_servers.py -q
```

Replace `hapi` with `medplum` or `aidbox`, and supply that container's actual
version and local FHIR base path. Quote a version that contains shell
metacharacters. For Aidbox, the FHIR base path is `/fhir` on the published
port, for example `http://localhost:8888/fhir`, and the container needs the
[Aidbox configuration](#aidbox-configuration) above. Use the same host name
the server puts in its own `next` links (for example `localhost` rather than
`127.0.0.1`), because pagination refuses links to another origin. When the local server requires
authentication, export a token it issued as `OPENMED_FHIR_REFERENCE_TOKEN`; the
test sends it only as a bearer header and checks that no result contains it. The test refuses non-loopback endpoints,
credentials in URLs, redirects, and proxy settings. It creates random synthetic
Patients, attempts to delete them in `finally`, and should run only against a
disposable database. Discard the container after a failed cleanup. Its
request helper is classified `operational` in
`scripts/security/effect_paths.json`: it only writes synthetic Patients to the
loopback endpoint that `ReferenceProfile` validates. No server
credentials or real clinical resources are bundled. Server authentication and
subscription provisioning remain caller-owned integration work.

The result serializer emits only matrix version, server, the escaped declared
software version, fixed case name, outcome, and fixed reason code. It omits
URLs, tokens, search values, resource bodies, generated IDs, server
diagnostics, and response headers. Raw HTTP exceptions are never copied into
results. Treat the optional container's own access logs as sensitive and
disable or isolate them according to the deployment's policy.
