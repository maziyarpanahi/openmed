# Public API Deprecation Policy

OpenMed treats its public Python API as a contract. Downstream clinical
integrations pin the package and expect imports and call signatures to keep
working across patch and minor releases. This policy defines what "public"
means, how the surface is protected in CI, and the process for making a
backwards-incompatible change when one is genuinely required.

## What counts as public

The supported public surface is exactly what the checker captures:

- Every name exported from `openmed.__all__`.
- Every name exported from the `__all__` of the public subpackages listed in
  `scripts/release/check_public_api.py` (`PUBLIC_SUBPACKAGES`): `openmed.core`,
  `openmed.processing`, `openmed.utils`, `openmed.clinical`, `openmed.eval`,
  `openmed.risk`, `openmed.interop`, `openmed.structured`, `openmed.mlx`,
  `openmed.multimodal`, `openmed.ner`, `openmed.zero_shot`, and
  `openmed.compliance`.
- Every name exported from a nested `openmed.multimodal.*` package declaring
  `__all__` in its `__init__.py`. Discovery walks the checkout in sorted order
  without importing candidates. Any underscore-prefixed package component
  excludes the entire private subtree. Plain `.py` modules and packages without
  `__all__` are excluded; public children of an export-free namespace are still
  discovered. Optional-dependency shims that cannot import are skipped during
  capture, using the same partial-install behavior as the fixed package list.
- Governance and write-back namespaces are checked on every PR too:
  `openmed.agent` and its `permissions`, `approvals`, `workflows`, `security`,
  and `tools` subpackages; `openmed.interop.fhir`, `openmed.interop.omop`,
  `openmed.interop.lineage`; and `openmed.mcp`.
- The experimental packages `openmed.training.federated` and
  `openmed.compliance.governance` (`EXPERIMENTAL_PACKAGES`), and every
  non-private module below them that declares `__all__`. Their members are
  tracked but recorded as experimental, so they are outside the compatibility
  promise; see
  [How the check treats experimental members](#how-the-check-treats-experimental-members).
- For every public callable (function or class), its parameter names, order,
  and which parameters are optional.

Anything not reachable through one of those `__all__` lists -- private modules,
underscore-prefixed names, backend shims, and internal helpers -- is not
covered and may change without a deprecation cycle. If you want a symbol to be
supported, add it to the relevant `__all__`. Experimental APIs are also outside
the compatibility promise until they graduate; see
[Experimental APIs](#experimental-apis).

## Compatible vs. breaking changes

The checker (`scripts/release/check_public_api.py`) classifies every diff
against the committed baseline (`scripts/release/public_api_baseline.json`).

**Backwards compatible (never fails CI):**

- Adding a new exported name.
- Adding a whole new public module.
- Appending a new positional parameter that has a default value, or adding an
  optional keyword-only parameter.
- Widening a callable with `*args` / `**kwargs`.
- Changing a parameter's default *value* (the baseline records only whether a
  default exists, not what it is).

**Breaking (fails CI unless announced):**

- Removing an exported name.
- Changing a member's kind (for example a function becoming a class).
- Removing or renaming a parameter.
- Reordering positional parameters.
- Making a positional-or-keyword parameter positional-only or keyword-only, or
  inserting an optional positional parameter before an existing one.
- Making a previously optional parameter required, or adding a new required
  parameter.

## Deprecation cycle

The v3.1 governance types, approval and permission contracts, workflow
operations, and FHIR/OMOP write-back APIs follow this same deprecation window.
Their inclusion in the per-PR baseline does not grant a pre-release exception
to the compatibility policy. New exports and optional parameters remain
compatible additions. Declared exports remain checked when optional backends
are unavailable; an unavailable callable's signature is not inferred from a
missing extra.

Backwards-incompatible changes are allowed, but only deliberately and with
warning. The required cycle is:

1. **Announce.** In the release that first deprecates a symbol, keep it working
   but emit a `DeprecationWarning` and document the replacement in the
   changelog and the affected docstring.
2. **Wait at least one full minor release and respect SemVer.** Give downstream
   users a complete minor-version warning window. A breaking removal or
   signature change may ship only in the next major release; the warning window
   is not permission to break a later minor release. See
   [Release Streams, SemVer, and Channels](../release/semver-and-channels.md).
3. **Record the intentional break.** When you finally remove or change the
   symbol, add an entry to `scripts/release/public_api_allowlist.json` under
   `announced_breaks`, keyed by the `module.name` location the checker reports,
   with a short justification (for example the deprecation version and the
   replacement). This is how you tell CI the break is sanctioned.
4. **Regenerate the baseline.** Run the update command below so the baseline
   reflects the new surface. Once the removed name is gone from the baseline,
   delete its now-stale allowlist entry in the same or a follow-up PR.

### Choosing a warning helper

Import the helpers from `openmed.utils.deprecation`. Each warning names the
first warning release and the planned removal release. Supply a replacement
where one exists.

- Use `@deprecated(...)` for a whole callable or class. Use
  `@deprecated_parameter("old_flag", since="4.3", remove_in="5.0",
  replacement="mode")` for an argument. The wrapped function keeps its
  signature and receives the original arguments. Explicit positional and
  keyword uses warn, including an explicit `None` or `False`.
- Assign `old_name = deprecated_attribute("new_name", since="4.3",
  remove_in="5.0")` in a class body to forward instance reads, writes and
  deletions to `new_name` with a warning.
- In an old module, assign `__getattr__ = deprecated_module(__name__,
  since="4.3", remove_in="5.0", replacement="package.new_module")` and keep a
  literal `__all__` listing the supported legacy exports. Accessing those
  names warns and returns the same object as the new module. The replacement
  is imported on first attribute lookup.
- Use `warn_deprecated("legacy_setting", "4.3", "5.0",
  replacement="new_setting")` for an environment setting, response field or
  other behavior outside the Python symbol inventory. Use a fixed code and
  keep input values out of it. The warning starts with `[legacy_setting]`.
  When OpenMed code warns on behalf of the application that called it, pass
  `stacklevel=2`. Python hides a `DeprecationWarning` attributed to library
  code under its default filters.

Native kits name the removal release in the deprecation message, for example
Kotlin `@Deprecated("Scheduled for removal in 5.0. Use acquireArtifact().")`,
Swift `@available(*, deprecated, message: "Scheduled for removal in 5.0.")`,
a TypeScript `@deprecated Scheduled for removal in 5.0.` tag or a Go
`// Deprecated: scheduled for removal in 5.0.` paragraph. The scheduled-removal
release check (`scripts/release/check_scheduled_removals.py`) reads `removal
in X.Y` or `removed in X.Y` from these messages, and a Python `remove_in`
literal, and fails a candidate at or above that release while the marker is
still in the tree.

The release API diff recognizes direct or module-qualified parameter
decorators, attribute descriptor assignments, and `__getattr__` module aliases
with a literal replacement path and `__all__`. A parameter warning appears in
the deprecation report with the `deprecated_parameters` names on the symbol.
The `deprecated` flag describes a whole symbol. Record non-symbol warnings in
the corresponding migration documentation.

## Experimental APIs

Experimental is a third stability level, beside stable and deprecated. An
experimental API ships so that early adopters can try it, but it is outside the
compatibility promise above until its feature reaches general availability
(GA).

### Marking an API experimental

There are two markers, and an experimental package uses both:

- **Module level.** Every module in an experimental package declares a literal
  dictionary at the top level. Release tooling reads it with `ast`, without
  importing the module, and
  `openmed.utils.stability.read_module_stability(path)` returns it (or `None`
  when the module has no declaration):

  ```python
  __openmed_stability__ = {
      "level": "experimental",
      "feature": "private_learning",
      "ga_target": "7.0",
  }
  ```

- **Function and class level.** `@experimental(feature=..., since=...,
  ga_target=...)` from `openmed.utils` records the same keys, plus `since`, in
  a read-only `__openmed_stability__` mapping on the decorated object, and emits
  the warning described below.

| Feature | Packages | GA target | GA criteria |
|---|---|---|---|
| `private_learning` | `openmed.training.federated`, `openmed.compliance.governance` | 7.0 | Sealed evaluation at independent sites, a pre-registered differential-privacy utility study, and a reviewed threat model |

Private learning runs under the versioned
[federated protocol profile](../training/federated-protocol-profile.md). Its
[threat model](../security/federated-learning-threat-model.md) is published as
a draft for the independent review that the GA criteria require.

`openmed.training.PRIVATE_LEARNING_STABILITY` is the private-learning
declaration as a read-only mapping. The structural test in
`tests/unit/utils/test_stability.py` discovers every module under both packages
from the filesystem and fails, naming the module, when one lacks that exact
declaration.

The private-learning metadata contracts released in v2.3 to v3.1
(`openmed/training/federated_*.py`, re-exported from `openmed.training`) are
not experimental. They keep every guarantee of this policy, and a stable API is
never relabelled experimental: doing so is a breaking change.

Do not re-export an experimental API through a stable namespace such as
`openmed.compliance` or `openmed.utils`: users of that namespace would not see
that it is experimental. If one is re-exported anyway, the checker still records
it as experimental, not stable. Import experimental APIs from their submodule
path.

### How the check treats experimental members

`scripts/release/check_public_api.py` gives every captured member a stability
level. It reads both markers from source with `ast`, the way
`scripts/release/api_surface_diff.py` recognises `@deprecated`, and never reads
the runtime `__openmed_stability__` attribute:

- A member is experimental when the module that exports it, the module that
  defines it, or a parent package of either declares `__openmed_stability__`
  with level `experimental`, or when its function or class definition is
  decorated with `@experimental`. Ancestry follows the dotted module path, so
  `openmed.training.federated_metrics` does not inherit the declaration of the
  `openmed.training.federated` package.
- To find the defining module, the checker uses the imported object's
  `__module__` for functions and classes, and follows `from ... import`
  re-exports in source for constants, aliases and exports that cannot be
  imported in the current environment.
- `openmed.training.federated` and `openmed.compliance.governance` are captured
  whenever they exist in the checkout, with every non-private module below them
  that declares `__all__`. The packages themselves are in the baseline even
  before their first export.
- The baseline records `"stability": "experimental"` on experimental members
  only. A member without the field is stable, so baselines written before v4.2
  still load and diff unchanged.

| Change | Result |
|---|---|
| Removal, kind change, signature change or promotion to stable of a member the baseline records as experimental | Listed under **Experimental changes**; never fails |
| A new experimental member | Listed under **Experimental changes**; never fails |
| A breaking change to a stable member | Fails unless `announced_breaks` names it, as before |
| A baselined stable member that is now experimental | Fails unless `experimental_reclassifications` names it |

Re-marking a stable member experimental withdraws its compatibility promise,
so it needs its own justified entry, keyed by the `module.name` location, in
the `experimental_reclassifications` table of
`scripts/release/public_api_allowlist.json`. An `announced_breaks` entry for the
same location does not cover it, and a signature break made in the same change
still needs its own `announced_breaks` entry. The private-learning contracts
released in v2.3 to v3.1 carry no marker and stay stable; a test checks that
for every one of them that `openmed.training` re-exports. `openmed.training`
itself is not yet a checked namespace, so those contracts are not in the
baseline until it is added.

After the pass or failure summary, the report lists **Experimental changes**,
each marked `EXPERIMENTAL` with its change kind and whether it would break
callers, and ends with an **Experimental surface** section that counts the
experimental members of each module.

### What may change in a minor release

Until GA, a minor release may do any of the following to an experimental API
without a deprecation cycle, a `DeprecationWarning`, or an allowlist entry:

- Rename, move, or remove a module, function, class, or parameter.
- Change a signature, default, return type, error type, or error code.
- Change a serialized record, schema version, or field set.

A patch release does not break an experimental API, except to fix a security
or privacy defect. Experimental status never relaxes OpenMed's privacy
defaults: experimental APIs stay local-first, add no telemetry or mandatory
network calls, and keep errors, logs, caches, and reports free of raw PHI and
input values.

### CHANGELOG rule

Every release that changes an experimental API records it in `CHANGELOG.md`.
A breaking change goes under `### Changed` or `### Removed` and starts with
`Experimental (<feature>):`, for example `Experimental (private_learning):
rename ...`, so users can find every experimental break by searching for that
prefix. A new experimental API goes under `### Added` and says it is
experimental. The release notes of each minor list the experimental features,
their GA targets, and the GA criteria that are still open.

### The experimental warning

Calling a decorated function, or instantiating a decorated class, emits one
`OpenMedExperimentalWarning` per feature per process; later calls do not warn
again. Importing an experimental module never warns. The warning subclasses
`UserWarning`, so Python shows it by default. Its message names the feature and
GA target and never includes argument values:

```text
OpenMed private_learning APIs are experimental until general availability,
targeted for OpenMed 7.0, and may change or be removed in a minor release.
Filter OpenMedExperimentalWarning to silence this warning.
```

Silence it in code by category:

```python
import warnings

from openmed.utils import OpenMedExperimentalWarning

warnings.filterwarnings("ignore", category=OpenMedExperimentalWarning)
```

Python applies `-W` and `PYTHONWARNINGS` before third-party packages can be
imported, so on the command line name the built-in `UserWarning` category and
match the start of the message instead:

```bash
python -W "ignore:OpenMed private_learning APIs are experimental:UserWarning" app.py
```

In pytest, the category can be named directly:

```toml
[tool.pytest.ini_options]
filterwarnings = ["ignore::openmed.utils.stability.OpenMedExperimentalWarning"]
```

To refuse experimental APIs instead, use `error` in place of `ignore`. Under an
error filter every call raises and the experimental code does not run.

### How a feature graduates

A feature graduates when its GA criteria are met and the maintainer signs off
the release. In the graduating release:

1. Remove the feature's `@experimental` decorators and module-level
   `__openmed_stability__` declarations, and drop its packages from the
   structural test.
2. Regenerate the public-API baseline. The check reports each graduated
   member's `experimental -> stable` change under **Experimental changes**
   without failing, the baseline records it as stable, and from then on the
   checker protects it like any other stable member. Export the graduated APIs
   through a stable `__all__` too if they should be reachable there.
3. Record the graduation in `CHANGELOG.md` under `### Changed` and in the
   release notes, naming the graduated modules.

Graduation is additive and can ship in a minor release. From that release on,
the APIs follow the stable rules of this policy, including the deprecation
cycle. The GA target is a plan, not a promise: if the criteria are not met by
then, a CHANGELOG entry moves the target and updates the declarations,
`PRIVATE_LEARNING_STABILITY`, and this page together.

## Working with the checker

Run the check locally exactly as CI does:

```bash
python scripts/release/check_public_api.py
```

It exits non-zero and prints the offending symbols when it finds an unannounced
breaking change. Additions and experimental changes are reported for
visibility but never fail.

When you have legitimately added public surface, or completed an announced
deprecation, regenerate the baseline and commit it:

```bash
python scripts/release/check_public_api.py --update
```

Review the resulting diff to `scripts/release/public_api_baseline.json` in your
PR: additions should look intentional, and any removals or signature changes
must correspond to an `announced_breaks` allowlist entry.

### Adding public multimodal subpackages

When a streaming, vision, or other nested multimodal package lands, declare its
supported exports in `__init__.py` (prefer a literal list or tuple). No addition
to `PUBLIC_SUBPACKAGES` or top-level re-export is required. Keep optional runtime
imports lazy so discovery and signature capture do not load models or require
network access. A dynamic top-level `__all__` assignment is also supported via
the imported package, while discovery itself remains import-free.

Run `python scripts/release/check_public_api.py --update` from that updated
checkout, review and commit the baseline diff with the package implementation,
then run:

```bash
python scripts/release/check_public_api.py
python -m pytest tests/unit/release/test_public_api_compat.py \
  tests/integration/test_public_api_multimodal.py -q
```

The coverage test requires every captured nested public package, including one
with an empty `__all__`, to appear in the committed baseline. Compatible
additions still pass the checker itself; this test prevents a new package from
remaining unprotected by an older baseline. Packages skipped for unavailable
optional dependencies do not create false coverage failures. Use an environment
with the relevant extra installed when intentionally baselining such a package;
review partial-install updates to avoid dropping existing optional surfaces.
Specific pending packages are added to the baseline when their implementations
land, rather than recording speculative APIs.

The checker is stdlib-only (`ast` / `inspect`). It reads each namespace's
literal `__all__` from source, then imports available objects to inspect their
callable signatures. Modules that cannot be imported in a given environment
(because an optional extra is missing) are skipped rather than reported as
removed. A declared export that is temporarily unavailable remains in the
snapshot but is not treated as a kind or signature change, so partial installs
never produce false breaks.

## OpenMedKit Swift and Kotlin APIs

The Swift package and the Android AAR have their own committed baselines,
which are produced with `swift-api-digester` and the Kotlin
binary-compatibility validator. A pull request that removes or changes a
public Swift or Kotlin declaration fails CI unless it refreshes the baseline
and names each affected symbol in a `docs/migration/` guide it adds or
modifies. See [Swift-Kotlin API Parity](../swift-kotlin-parity.md#public-api-baselines)
for the regenerate commands.

## v3.1 security-remediation exception

The maintainer explicitly approved a narrow security exception on 2026-10-20
for v3.1.0, superseding the proposed v4.0 boundary. This release deliberately
removes privacy-sensitive fields present in v3.0.0. Preserving their original
behavior would preserve the exposure being fixed. These are breaking changes,
not backward-compatible aliases; consumers must follow the
[3.0-to-3.1 migration guide](../migration/3.0-to-3.1.md).

The exception covers only the two remediations below, including their
constructor and serialized-record changes. It waives the normal warning window
and major-version requirement only for this release. The release gate permits
exactly their ten field removals, including re-exports, against v3.0.0; it
retains the breaking count, migration hash and named exception in signed
evidence. A missing migration entry, additional break, different baseline or
different minor/patch target fails closed. v3.2 and all other APIs retain the
normal compatibility policy.

- `openmed.agent.approvals.ApprovalReceipt` removes `reviewer_role`,
  `consumed_at` and `expires_at` from its public constructor and receipt. These
  protected attributes belong to `ApprovalAuthorization`, returned through
  `consume_authorization`; use its approved value-free receipt projection for
  audit output. The public receipt is not a reusable authorization credential.
- `openmed.risk.AggregateDPRelease` removes `noise` and `seed_digest` from its
  constructor and public release record. The exact noise draw permits reversal
  of the release's differential privacy. Use the released `value` and its
  privacy accounting; obtain releases through the reviewed aggregation factory
  rather than reconstructing a public record with the hidden draw.

These contracts are also reachable through `openmed.agent.approvals.tokens`
and `openmed.risk.aggregate_dp`; their field removals must be named in the
release migration guide. The per-PR checker reports the two exported
constructor locations above. Its reviewed baseline already contains the safe
constructors, and the production allowlist is empty.
The release-level static diff still compares against the immutable v3.0.0 tag;
refreshing a per-PR snapshot does not erase release migration requirements.
