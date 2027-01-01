# Release budget checklist

OpenMed keeps package-size and core-import budgets in
`gates/release_budgets.json`. The build job enforces these values on
`ubuntu-latest` after creating the distribution artifacts.

## Before a release

1. Build the wheel into an empty `dist/` directory:

   ```bash
   uv run --with build python -m build
   ```

2. Enforce the wheel budget and record installed footprints for the core,
   Chinese, and Indic profiles:

   ```bash
   python scripts/release/check_size_budget.py \
     --skip-build \
     --wheel-dir dist \
     --report size-budget-report.json
   ```

   The script can also build the wheel itself when `build` is available in the
   selected Python environment. Omit `--skip-build` and point `--wheel-dir` at
   an empty directory.

3. Install the built core wheel, then enforce the fresh-import budget:

   ```bash
   uv pip install --system dist/*.whl
   python scripts/release/check_import_budget.py
   ```

The committed wheel baseline is 10,570,019 bytes. Its maximum is 11,627,021
bytes, which provides 10% headroom. A fresh `import openmed` must remain at or
below 300,000 cumulative microseconds on `ubuntu-latest`, and it must not load
`jieba`, `opencc`, `pypinyin`, or `indicnlp`.

The baseline records `master` commit
`c2fb96e5b71d8a24c4d4e14c701b67b2cbb5b6d9`, the v4.2.0 line. A clean archived
rebuild with Hatchling 1.33.0 measured 10,570,019 bytes, 1,995 wheel members,
SHA-256 `f9aa793fcd0ee328736f695d6682baa050f38cc569b84f4ac6c77d4fdb293bbf`.
The refresh PR's build job independently rebuilds the frozen base on
`ubuntu-latest` and requires its measured size to equal the proposed baseline;
the local reproduction is not a substitute for that hosted check.

The v4.1 and v4.2 releases grew the wheel 8.9% over the v4.0.0 baseline, so
the v4.3 integration wheel, 10,703,078 bytes (2,032 members), measured 27,512
bytes over the old maximum. It is 1.3% above this baseline. The growth is
first-party Python source plus the bundled intended-use registry and other
JSON schemas, with no model weights, fixtures or build caches. The headroom
stays at 10%.

The v4.0.0 baseline, 9,705,060 bytes, recorded `master` commit
`5b79cae5df6bc22b0fcdc799be480ee4ffc23c57`.

The previous baseline, 8,687,399 bytes, recorded `master` commit
`174fd485c1539119d6dccebdca9a9526a0f0e7e1` with 12% headroom. Before it,
7,848,985 bytes recorded `master` commit
`ac3b2df82fa547a395d6b24722e556d32b2b6c2e`.

The prior baseline, `a88fe2feb699fd1945d053859998e54e00237825`, rebuilds with
its documented Hatchling 1.32.4 at 7,036,059 bytes and 1,495 wheel members.
Current master has 1,637 members and 812,926 bytes of accepted growth,
principally synthetic generators, FHIR adapters, anonymization and language
bundles, clinical exporters, agent workflows, schemas and evaluation code.
Every packaged source/resource payload matches its frozen Git revision,
including the explicitly remapped adversarial corpus. The remaining members
are generated distribution metadata. There are no bundled model weights or
build-cache files. This refresh changes no wheel payload, compression, 10%
headroom policy or import limit.

The JSON size report records the wheel size plus total site-packages bytes for
`openmed`, `openmed[zh]`, and `openmed[indic]`. Each language profile includes
its byte delta from the core installation. CI uploads this report beside the
wheel and source distribution in the `dist-packages` artifact.

## Distribution metadata

After building, check that the wheel's `METADATA` and the sdist's `PKG-INFO`
match `pyproject.toml`, then run twine's strict check:

```bash
python scripts/release/check_dist_metadata.py --dist-dir dist
uvx --from 'twine==7.0.0' twine check --strict dist/*
```

The script compares `Requires-Python`, the `Programming Language :: Python`
classifiers, the PEP 639 `License-Expression` and the `License-File` entries
with `[project]`, and confirms every listed license file ships in each
artifact. `license` must be an SPDX expression string and `license-files` a
list of literal paths. Failures print one issue code per line (for example
`wheel: license_expression_mismatch`) and exit 1. The CI build job runs both
commands right after `uv build`.

## Bumping a budget

Budget changes require a reviewed edit to `gates/release_budgets.json`; CI does
not accept environment-variable overrides.

1. Rebuild the wheel from current `master` on `ubuntu-latest`.
2. Set `baseline_bytes` to the measured wheel size.
3. Set `maximum_bytes` to `ceil(baseline_bytes * 1.10)`, retaining
   `headroom_percent: 10`.
4. For an import-budget change, update
   `maximum_cumulative_microseconds` and explain the regression or intentional
   startup work in the pull request.
5. Run both checks above and include the resulting measurements in the review.

For a pull request that changes the budget file, CI independently archives and
builds the event's frozen base commit. A different measured wheel size fails
the build, and CI retains the baseline artifacts. Re-measure and update the
baseline if `master` has changed; do not use an environment override or disable
the comparison.

Do not raise a budget merely to make an unexplained regression pass.

## V3 Journey release packet

The v3 Journey release decision aggregates ten typed evidence lanes, verifies
the tagged checkout and frozen input digests, checks artifact freshness and
license boundaries, and writes a signed value-free packet. Before running it,
set `OPENMED_JOURNEY_RELEASE_KEY` from a secret manager to a secret of at least
32 bytes; do not put the secret in a command, shell history, or repository file.

```bash
python scripts/release/journey_release_gate.py \
  --manifest journey-release-manifest.json \
  --output journey-release-packet.json
```

The command returns `0` only for `READY`, `1` for a signed `NOT_READY` packet,
and `2` when no safe decision can be produced. It does not publish, promote,
download, or mutate release inputs. See
`docs/release/v3.0-journey-release-gate.md` for the complete manifest,
performance, licensing, exception, signing, and verification contracts.

## V4.0 OpenMedKit release packet

The portable-kit gate (planned as v3.5, folded into v4.0) binds one candidate
commit to the kit artifacts, the frozen support matrix, the device
qualification report, bundle, parity, license and threat-model digests,
test-lane results and moved P1/P2 items, then writes a signed value-free
packet with the Journey gate's canonicalization and HMAC signing. Set
`OPENMED_KIT_RELEASE_KEY` from a secret manager or pass `--signing-key-file`.

```bash
python scripts/release/kit_release_gate.py \
  --manifest kit-release-manifest.json \
  --output kit-release-packet.json
python scripts/release/kit_release_gate.py \
  --verify kit-release-packet.json --require-ready
```

A build returns `0` only for `READY`, `1` for a signed `NOT_READY` packet and
`2` when no safe decision can be produced; `--verify` returns `0` only for a
valid packet. Neither mode tags, publishes or promotes. See
`docs/release/v4.0-kit-release-gate.md` for evidence kinds and reason codes.

## V4.0 secure-service release packet

The service gate (planned as v3.4, folded into v4.0) binds one candidate
commit to the security-profile report, no-egress attestation, recovery-drill
report, migration rehearsal matrix, protocol map, synthetic fixtures, the
controlled failure-code inventory, the P0 status and the service threat
model. It fails while any P0 in `openmed/eval/data/service_release_p0.json`
is open, moved or missing evidence. Set `OPENMED_SERVICE_RELEASE_KEY` from a
secret manager or pass `--signing-key-file`.

```bash
python scripts/release/service_recovery_drill.py --output drill.json
python scripts/release/service_release_gate.py \
  --write-failure-codes failure-codes.json --candidate "$(git rev-parse HEAD)"
python scripts/release/service_release_gate.py \
  --manifest service-release-manifest.json \
  --output service-release-packet.json
python scripts/release/service_release_gate.py \
  --verify service-release-packet.json --require-ready
```

A build returns `0` only for `READY`, `1` for a signed `NOT_READY` packet and
`2` when no safe decision can be produced; `--verify` returns `0` only for a
valid packet. Nothing is tagged, published or deployed. See
`docs/release/v4.0-service-release-gate.md` for evidence kinds and reason
codes.

## Retraining recipe proposals

`retrain_queue.py` consumes the committed aggregate-only input contract at
`gates/retrain_trigger_inputs.json`. It writes the complete decision evidence
and queued JSONL records separately, then updates `recipes/<family>.yaml` only
for families whose weighted score reaches the configured threshold:

```bash
python scripts/release/retrain_queue.py \
  --queue-output artifacts/retrain-trigger/retrain_queue.jsonl \
  --evidence-output artifacts/retrain-trigger/decision_evidence.json \
  --summary-output artifacts/retrain-trigger/dispatch_summary.json
```

The scheduled workflow uploads queue and decision evidence as workflow
artifacts. It opens a configuration-only pull request when a recipe actually
changes. The workflow never trains, converts, or publishes model artifacts;
the normal downstream release gates remain mandatory before promotion.

## v3.1 agent candidate decision

`python scripts/release/agent_release_gate.py` shares the exact-source runner
with `openmed gates agent-release`. Supply a full source SHA, local wheel/sdist,
tool catalog, policy, source-bound aggregate evidence, private signing-key file
and a new output path outside the checkout. See the [candidate input and
verification contract](../../docs/evaluation/v3.1-agent-gates.md#exact-source-candidate-runner).
The command never builds, tags, publishes or creates a release; its exit codes
are 0 for READY, 1 for signed NOT_READY, and 2 for configuration/output errors.
