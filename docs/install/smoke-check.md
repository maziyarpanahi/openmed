# Offline install smoke check

`smoke_check.py` verifies a completed OpenMed installation without downloading
packages, models, or other runtime data. Run it from a clean environment after
installing the package:

```bash
python scripts/install/smoke_check.py > install-smoke.json
```

The command uses only the `openmed` entry point installed beside the selected
Python interpreter (it does not fall back to another `openmed` on `PATH`) and
checks three things:

- `openmed --version` starts successfully and matches the installed package
  metadata.
- `openmed models validate --json` can read the bundled model manifest.
- A synthetic, in-memory redaction preview is deterministic and privacy-safe.

The child processes receive `OPENMED_OFFLINE=1` together with the Hugging Face
and Transformers offline flags. They run with a temporary home, cache, and
configuration directory and a search path restricted to the selected Python
environment. Their stdout/stderr are never copied into the report. The report
contains only stable statuses, counts, a metadata-confirmed package version,
and SHA-256 hashes of synthetic surfaces. A successful run exits `0`; any
failed check exits `1`.

Use another installed environment explicitly when needed:

```bash
python scripts/install/smoke_check.py --python /path/to/venv/bin/python
```

This is an install/runtime evidence check, not a compliance certification or a
clinical decision guarantee.

## Clinical brief installation profiles

Add `--brief-profile core` for a **minimal, non-editable** installation, or
`--brief-profile adapters` for an installation with exactly the declared
`[cli,service,mcp]` extras. Neither profile installs MLX, PyTorch, Transformers,
model weights or training data. The profiles intentionally reject environments
containing those runtimes: they verify the missing-runtime contract separately
from model qualification.

Both profiles exercise the Python brief composer, reviewed synthetic provider
injection, the installed CLI entry point, private summary/audit separation,
exclusive output creation, typed missing-runtime errors and full-chain privacy
sentinels. The adapter profile additionally exercises REST, the Python REST
client and the read-only MCP adapter through in-memory transports. Test scores
are synthetic fixtures, not calibrated model evidence or clinical validation.

The adapter profile then checks every service transport against one shared
service runtime whose model loader is a synthetic stand-in. The stand-in tags
only a synthetic marker and never touches weights, tokenizers, caches or the
network:

| Check | What it proves |
| --- | --- |
| `rest_pii_extract` | `POST /pii/extract` returns the expected label and offsets, and an unserved model is refused with `model_not_served` without echoing input. |
| `graphql_query` | One `deidentify` query on `/graphql` returns the masked synthetic text with no errors. |
| `grpc_stubs` | The generated `openmed.service.proto.generated` stubs are packaged files, import from the installed tree and describe `openmed.service.v1.OpenMedService`. |
| `grpc_loopback` | A gRPC server bound explicitly to `127.0.0.1` on an ephemeral port serves one `Extract` RPC that matches the REST offsets, and refuses an unserved model with `INVALID_ARGUMENT`. |

Probes run under `python -I` in a temporary directory outside the checkout.
They reject editable installs, check imported module locations, and require
the repository root to be absent from `sys.path`. Python outbound connection
and DNS calls are blocked during application operations, with an empty cache
and offline flags. Windows event-loop self-pipe setup happens before the guard.
REST and GraphQL run in memory; the only listener is the adapter profile's
loopback gRPC server, which is stopped before the probe ends. These guards are
test controls, not an OS-level security sandbox for untrusted native code.

## Experimental private-learning profile

Add `--brief-profile federated` for an installation with only the
experimental `[federated]` extra. The probe is metadata-only: it builds a
synthetic federated round lifecycle, schedule, round status and aggregate
metric envelope with the released `openmed.training.federated_*` contracts and
validates each one against `openmed.training.private_training_schemas.build_schema`
with an offline Draft 2020-12 validator that refuses remote references. It
never trains, aggregates, loads weights or opens a socket.

| Check | What it proves |
| --- | --- |
| `installed_origin` | The probe imports the non-editable installed tree, not the checkout. |
| `training_framework_absent` | `torch`, `transformers` and `flwr` do not resolve in the environment. If any does, the check fails with the stable reason `training_framework_present`. |
| `federated_extra` | The installed metadata declares the `federated` extra, its requirements are installed, none is a training framework or DP training library, and `cryptography` resolves. |
| `federated_metadata` | Each synthetic projection validates against its catalog schema, a site-identifying field is refused, and the lifecycle, schedule and metric envelope round-trip through `from_dict`. |
| `no_network` | No outbound connection or DNS call happened, no training framework resolves, and every imported `openmed.` module lives in the installed tree. |

Modules are resolved with `importlib.util.find_spec`, never imported, so the
check cannot run a planted package's startup code. The extra is experimental;
see the [troubleshooting guide](../troubleshooting.md) for its install lines.

Resource checks load the packaged review-packet schema, thresholds and synthetic
grounding vocabulary using `importlib.resources`. Unix outputs must have mode
`0600`; Windows checks readable/writable regular files and exclusive-create
behavior, **not** Unix permission bits or unverified Windows ACL guarantees.

To reproduce the complete CI lane from the checkout:

```bash
uv build --out-dir /path/to/artifacts
uv export --frozen --no-hashes --no-emit-project --extra cli --extra service --extra mcp --extra federated --output-file /path/to/constraints.txt
python scripts/install/smoke_check.py --artifacts /path/to/artifacts --constraints /path/to/constraints.txt --report /path/to/smoke.json
```

The artifact directory must contain exactly one wheel and one sdist. This
**explicit artifact mode** uses `uv` to install package/build dependencies in
fresh disposable environments; dependency preparation may use the network.
Runtime probes do not. Each artifact is tested with core and adapter installs,
then with two negative controls, each installed from a disposable damaged copy:

| Control | Omitted from the copy | Must fail only at |
| --- | --- | --- |
| `missing_resource` | the review-packet schema (core install) | `packaged_resources` |
| `missing_proto_stubs` | every generated protobuf stub (adapter install) | `grpc_stubs` |

Each artifact is then tested with a `federated` install and one environment
control. The control installs the unmodified artifact with `[federated]`, then
writes an empty synthetic `torch` package into the disposable environment's
`site-packages`; no real framework is downloaded:

| Control | Planted in the environment | Must fail only at, with reason |
| --- | --- | --- |
| `training_framework_present` | an empty `torch` stand-in (federated install) | `training_framework_absent`, `training_framework_present` |

A control passes only when exactly that check fails (and, for the environment
control, with that reason), and a resource control refuses to run against an
artifact that already lacked the resource. An environment control whose
stand-in cannot be placed inside the disposable environment reports
`control_setup_failed`. The original artifacts and existing environments are
never modified. Each row records the artifact
type, profile, the original artifact's SHA-256 digest and fixed pass or fail
codes; install rows also list each check, including the metadata-confirmed
package version and synthetic-surface hashes. Installer output, request and
response bodies, traceback contents and local paths are not relayed to
reports. A successful lane has twelve passing rows: core, adapter and
federated installs plus three controls for each of the wheel and the sdist.

## Offline `openmed[pii]` redaction profile

`--profile pii` checks the smallest de-identification install end to end:

```bash
uv build --wheel --out-dir /path/to/artifacts
uv export --frozen --no-hashes --no-emit-project --extra pii --output-file /path/to/pii-constraints.txt
python scripts/install/smoke_check.py --artifacts /path/to/artifacts --profile pii \
  --pii-python 3.12 --constraints /path/to/pii-constraints.txt --report /path/to/sdk-pii.json
```

The profile builds a synthetic `openmed-pii-model-en` companion wheel. It uses
`packaging/pii-model-en/build_wheel.py` with the tiny synthetic ONNX classifier
in `tests/fixtures/onnx/tiny_pii`, so no weights are downloaded. It creates a
fresh virtual environment and installs the OpenMed wheel with `[pii]` plus the
companion. As in the artifact mode above, only this installation step uses
`uv` and may download dependencies. The profile then writes a socket guard as
`sitecustomize.py` into the environment's `site-packages`. While
`OPENMED_SMOKE_NETWORK_LOG` is set, the guard refuses every `connect`,
`connect_ex`, `create_connection` and `getaddrinfo` call and appends one fixed
line to that log. The checks run in order with the offline flags set, and they
stop at the first failure:

| Check | What it proves |
| --- | --- |
| `network_guard` | A control connection to the unroutable TEST-NET-1 address is refused and recorded, so the guard is active. |
| `torch_absent` | `torch` and `transformers` do not resolve in the environment. |
| `pii_redact` | The installed `openmed redact` entry point redacts a synthetic two-line note with the default model and exits 0. |
| `identifiers_removed` | None of the six synthetic identifiers remains, and the line count is unchanged. |
| `bundled_model_source` | The default `openmed.deidentify()` reports `model_source == "bundled"`, so the companion files were used. |
| `no_network` | The guard recorded no connection attempt. Any attempt fails the profile. |

The guard patches Python's `socket` module. It does not catch native code that
opens sockets without Python. The report holds fixed check names, reason codes,
counts and the wheel's SHA-256 digest. It never holds note text, installer
output or paths. ONNX Runtime publishes no wheels for the newest supported
interpreter, so CI runs this profile with `--pii-python 3.12` on Linux and
macOS.

