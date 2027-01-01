# Dependency Policy

OpenMed treats vulnerable Python dependencies and GitHub Actions as release
blockers when a fixed version is available.

## CI Scanner

The CI security job installs OpenMed with development extras, then runs
`scripts/security/pip_audit_gate.py`. The gate wraps `pip-audit`, writes
`pip-audit-report.json`, and fails when an advisory has a known fixed version.
Fixable advisories must be resolved by upgrading the affected dependency.

The gate allows time-boxed ignores from `docs/security/pip-audit-ignore.toml`
for advisories that do not have a usable fix yet. Unfixable advisories without
an active ignore fail CI so exceptions stay visible. Each ignore must include:

- `id`: the vulnerability ID reported by `pip-audit`
- `reason`: why the advisory cannot be fixed immediately
- `review_by`: an ISO date for re-checking the exception

Expired ignores fail CI. Remove an ignore as soon as the dependency can be
upgraded.

## Restricted vocabulary redistribution gate

The offline `scripts/release/check_license_policy.py` gate checks the checkout
(including test fixtures, documentation, examples and Docker build contexts)
as well as the built wheel and source distribution. Existing restricted
filename checks remain, and each regular file or distribution member is
checked for recognizable RF2 headers, restricted-source 18-field MRCONSO RRF
records, and CPT-specific code/descriptor table headers or repeated recognizable
descriptor records, regardless of filename. The [AMA data-file description](https://www.ama-assn.org/practice-management/cpt/easily-import-codes-using-new-cpt-2015-data-file)
documents fixed-field and tab-delimited formats;
[descriptor widths](https://www.ama-assn.org/practice-management/medicare-medicaid/get-definitive-resource-medicare-coding-and-billing)
and [alphanumeric code structure](https://www.ama-assn.org/practice-management/cpt/category-ii-codes)
provide conservative additional signatures. A generic numeric-code table with
no distinguishing layout is not sufficient to establish CPT content.
Only a bounded 64 KiB prefix plus one byte is read: this is a signature gate,
not a general content classifier or a recursive nested-archive scanner.

The digest allowlist in the gate is restricted to reviewed, wholly synthetic
fixtures, identified by SHA-256 of the complete original bytes (at most 64 KiB).
No pathname exemption is accepted. A changed or appended fixture must be
reviewed again. Do not add licensed vocabulary records or patient data to an
exception. The current repository needs no digest exceptions.

To check locally, build into an external temporary directory and pass both
artifacts explicitly:

```sh
python scripts/release/check_license_policy.py
uv build --out-dir /tmp/openmed-license-check
python scripts/release/check_license_policy.py \
  --wheel /tmp/openmed-license-check/*.whl \
  --sdist /tmp/openmed-license-check/*.tar.gz
```

Findings report only checkout-relative or archive entry paths, not contents.

## Image dependencies and Python compatibility

The `agents`, `beam`, `llamaindex`, `mlx`, `multimodal`, and `ocr-paddle` extras
require Pillow 13 in both wheel metadata and the frozen lock.
[Pillow 13 drops Python 3.10](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html#python-3-10),
which OpenMed no longer supports either. The base SDK remains Pillow-free.
Upgrade legacy image environments before processing untrusted input; vulnerable
Pillow is unsupported. The lock also requires Certifi 2026.10.19. No audit
exception is added.

Pillow tests run on every supported Python version. Beam needs the explicit,
DirectRunner-tested
[installation overrides](../integrations/beam.md); pip does not inherit uv
project overrides. Other runners and image transforms need separate validation.
Brand checks retain generator-version provenance, master bytes, derivative
pixels and committed hashes; upgrades do not authorize image drift.

## Optional storage and locking dependencies

Affected extras publish the October 20 security floors: `aiohttp>=3.14.4`,
`banks>=2.5.1`, `mako>=1.4.2`, `multidict>=6.9.1` and `tinytag>=2.3.0`.
The frozen lock agrees; core dependencies and AWQ's Linux-only boundary remain
unchanged. NLTK's former time-limited exception is [retired](dependency-risk.md).

Filesystem profiles require `fsspec>=2026.6.0` and `jinja2>=3.1.6` for
[reference-template execution](https://github.com/fsspec/filesystem_spec/security/advisories/GHSA-27vj-qcqg-25rc)
and [attr/format traversal](https://github.com/pallets/jinja/security/advisories/GHSA-cpwx-vrp4-4pq7).
Tests reject both traversal forms across all three template paths while retaining
variable interpolation. Downstream protocol checks occur too late to replace
these fixes. The cloud lock pairs fsspec and s3fs 2026.6.0.

Locking profiles use `filelock>=4.3.3`, which needs the
[Python 3.11 floor](#python-311-floor-and-the-snowflake-filelock-override).
Setuptools-backed profiles and container recipes require 84.1.0 for the
namespace-file path fix.

Snowflake 4.x still caps filelock below 4. The repository overrides that cap;
its cache persistence, lock contention and local Snowpark UDF tests validate the
combination. Use `uv sync --frozen --extra snowflake` from this checkout.
Ordinary pip cannot resolve the secure Snowflake extra on Python 3.11+ until
upstream lifts its cap. Live Snowflake sessions require separate validation.

## Optional graph and Beam dependencies

The `langgraph` and `agents` profiles require `langgraph-sdk>=0.4.4` to address
[resource-scoped authorization action handling](https://github.com/langchain-ai/langgraph/security/advisories/GHSA-fvww-7h3r-vfhp).
The `beam` profile requires `pymongo>=4.18.3` for the upstream URI host-parsing
and BSON buffer-size fixes and CVE-2026-106435. Both floors are published and
mirrored in the frozen resolver constraints without overriding parent dependency
bounds. Neither package is added to the base or development-only environment.

The frozen resolver also requires the patched transitive releases
`dnspython>=2.9.2` (CVE-2026-114605 and CVE-2026-128089, through `airflow`
and `beam`), `msgpack>=1.2.3` (CVE-2026-114613, through `ray`),
`nltk>=3.10.4` (GHSA-j456-xh4h-cpf2, through the NLTK-backed integration
extras) and `tornado>=6.6.1` (CVE-2026-115927, CVE-2026-116577,
CVE-2026-116578 and CVE-2026-126347, through the notebook and development
tooling).

PyMongo 4.18 requires MongoDB Server 4.4 or newer. OpenMed has no native MongoDB
storage API, but callers using upstream Beam MongoDB IO must account for that
[driver compatibility change](https://www.mongodb.com/docs/languages/python/pymongo-driver/current/reference/upgrade/).
No scanner threshold or vulnerability exception is changed by these upgrades.

## Optional model runtimes

Torch-backed extras require `torch>=2.13.0`, including extras that bring Torch
transitively through model, quantization, or OCR packages. The same floor applies
to current container, standalone, model-smoke, and conversion recipes. Torch
remains optional: the base SDK, CLI, MCP, and minimal ONNX Runtime profiles do
not install it. The SDK supports Python 3.11 and newer.

This floor includes the fixes for the
[weights-only checkpoint advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p),
[TorchScript advisory](https://github.com/advisories/GHSA-rrmf-rvhw-rf47), and
[LSTM-cell advisory](https://github.com/advisories/GHSA-qfhq-4f3w-5fph).
It is a dependency boundary, not a claim that every model artifact or converter
has been qualified. Do not enable remote model code or relax artifact-integrity
controls to work around an incompatible model.

Torch 2.13 publishes wheels for Linux aarch64/x86_64, Windows AMD64, and macOS
14+ Apple Silicon. It does not provide an Intel macOS wheel. A failed
optional runtime installation on an unsupported platform must not downgrade to
a vulnerable release or raise the base SDK's Python minimum. Use a supported
runtime/platform or an independently validated non-Torch path.
The PyPI Linux Torch 2.13 distribution depends on CUDA 13 packages; recheck GPU
architecture and driver compatibility before deployment. The reference Docker
recipe selects the upstream CPU wheel index instead. macOS CPU/CoreML smoke
tests do not qualify CUDA, AWQ, or GPTQ execution on a production GPU.

Audit the exact optional profile used by a deployment, not only the CI `dev`
environment. For example, after a frozen `dev,hf,service` sync, run the same
dependency gate without changing that environment. Advisory IDs without usable
fixes still require the explicit, time-boxed process above; a Torch upgrade is
not an exception for other packages. Prefer operator-selected, pinned, trusted
artifacts and safetensors where available, but do not treat those controls as a
substitute for dependency updates or a general guarantee about native parsers.

The scanned root and published multi-architecture service containers use the
same digest-pinned runtime bases and library/tooling repairs. Their build context
copies only the Python package, required package metadata, retained registry
files and bundled synthetic red-team fixture, not unrelated desktop source
trees. Dependencies are checked before the installer is removed from the final
runtime. Add optional packages by rebuilding the image; the production image is
not an interactive package-installation environment. Scan the actual final
image, including vendored dependencies, rather than assuming the installed
top-level versions or the repository lock describe all of its contents.

The PyTorch CPU wheel index also serves its own, older copies of Torch's
dependencies. The service images therefore install patched PyPI releases of
`filelock` and `setuptools` before Torch, so Torch's unpinned `filelock`
requirement is already satisfied and the CPU index cannot replace it. The
universal lock separately requires `brotlicffi>=1.2.1.0` and
`setuptools>=84.1.0`.

## Python 3.11 floor and the Snowflake filelock override

OpenMed requires Python 3.11 or newer. Python 3.10 reached end of life in
October 2026, and `filelock` 4.1.1 and later, including the 4.2.1 release that
fixes CVE-2026-112940, CVE-2026-112913 and CVE-2026-112907, require Python 3.11.

Every `snowflake-snowpark-python` release requires
`snowflake-connector-python<5`, and the connector's 4.x releases cap
`filelock<4`. The universal lock therefore overrides that cap with
`filelock>=4.3.3` rather than dropping the `snowflake` extra. The connector uses
only `FileLock`, `BaseFileLock` and `Timeout` for its OCSP and CRL caches.
filelock 4's breaking change is limited to the `SoftReadWriteLock` on-disk
protocol, which the connector does not use. Its cache save, lock-timeout,
fork, thread-local CRL and cleanup paths were exercised offline with filelock
4.2.4 before the override was adopted. Recheck this when the connector or
Snowpark changes its `filelock` or connector bounds, and remove the override
once Snowpark accepts a connector release without the cap.

The override has two visible effects. `uv pip check` reports the connector's
declared `filelock<4` requirement in a frozen `snowflake` environment, and pip
does not inherit uv project overrides, so ordinary pip cannot resolve the
`snowflake` extra until upstream lifts the cap. Use the frozen environment the
[Snowflake guide](../snowflake-udf.md) shows.

## Android dependency locking and verification

Every Android Gradle module (the `:openmedkit` library, the optional
`:openmedkit-mlkit` module, the `:consumer-r8-smoke` app and each demo app)
locks its resolvable configurations in a committed `gradle.lockfile`.
`android/gradle/dependency-locking.gradle.kts` applies this to every
subproject in STRICT mode. A dependency added or upgraded without a lockfile
update fails resolution, and so does a new module or configuration that has
no lock state. Only configurations the build never resolves are left
unlocked: Kotlin's IDE-only `*DependenciesMetadata` configurations and the
legacy `default` and `archives` configurations.

`android/gradle/verification-metadata.xml` records a SHA-256 checksum for every
artifact and metadata file the build downloads, including the Android Gradle
Plugin, Kotlin tooling and the `aapt2` binary for Linux, macOS and Windows
hosts. Gradle fails the build when a downloaded file has no matching checksum.
Only IDE-downloaded `-sources.jar` and `-javadoc.jar` files are trusted
without one.

Android CI runs `./gradlew verifyDependencyLocks`, which resolves every locked
configuration in every module. It also runs a negative control: it adds one
already-verified dependency to the library's release classpath through an init
script and requires the build to fail on the lock state.

After an intentional dependency change, regenerate both files on the same
branch from `android/` with JDK 17 and the Android SDK:

```bash
./gradlew verifyDependencyLocks --write-locks
./gradlew build :openmedkit:publishReleasePublicationToMavenLocal \
  verifyDependencyLocks --continue --write-verification-metadata sha256
```

Review the lockfile and checksum diff like any other dependency change. Gradle
records only the artifacts the build resolves on the current host. When the
Android Gradle Plugin version changes, resolve the new `aapt2` version's
`linux`, `osx` and `windows` classifiers in the same run so that every host
keeps a checksum. `tests/unit/android/test_android_dependency_locking.py`
checks that every locked module has a checksum entry and that the library lock
matches the version catalog.

## Dependabot

Dependabot checks Python packages and GitHub Actions weekly. Python dependency
updates are grouped into one pull request, and GitHub Actions updates are
grouped into one pull request. Dependabot PRs are reviewed and tested manually;
auto-merge is intentionally out of scope.

Dependabot also checks the OpenMedKit platform kits weekly: npm (each package
under `js/` and `clients/typescript`), Gradle (`android/`), Swift (the root and
`swift/OpenMedKit` packages) and Cargo (the Tauri crate). For each of these
ecosystems, minor and patch version updates are grouped into one pull request,
while major updates and security updates open their own pull requests, as for
GitHub Actions. A Gradle update must also refresh the lockfiles and
verification metadata above before it can pass Android CI.

## GitHub Actions references and permissions

Remote actions in workflows and local composite actions must use full commit
SHAs, with the upstream version in a comment. Resolve each SHA from the action's
own repository; a pin freezes that revision but does not establish that its code
is safe. Keep Dependabot's GitHub Actions updates enabled and review the upstream
changes before accepting a new pin.

The CI repository-policy job enforces immutable references. Run the same checks
locally without network access:

```bash
python scripts/release/check_github_actions_refs.py --require-sha
python scripts/release/check_github_actions_refs.py --require-sha --workflows-dir .github/actions
```

Grant publishing, attestation, and OIDC permissions only to jobs that use them.
The container workflow's test jobs use `contents: read`; its publish job receives
the write permissions after both test jobs pass and is excluded from pull requests.

## Static Analysis

Bandit still runs in CI. The full report is uploaded as `bandit-report.json`,
and the job blocks on high-severity findings so new critical issues are not
lost in the existing lower-severity backlog.
