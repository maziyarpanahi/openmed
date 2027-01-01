# Checking stored records with `openmed migrate`

`openmed migrate` checks stored records against the
[record migration registry](../api/record-migrations.md) and re-anchors
pre-5.0 audit chains on the unified audit chain (see
[`openmed migrate audit-chain`](#re-anchoring-a-pre-50-audit-chain-with-openmed-migrate-audit-chain)).
It also rewrites removed Python aliases in your source files with
[`openmed migrate code`](#rewriting-removed-python-aliases-with-openmed-migrate-code).

`openmed migrate check` tells you whether one stored OpenMed record (a review
packet, a decision result, a budget ledger snapshot, a canonical span or any
other family in the [record migration registry](../api/record-migrations.md))
is current, and what a migration to the current version would change. By
default it is a dry run: the command reads the file, migrates a copy in
memory, prints a value-free report and writes nothing. Add `--write` to
replace the file with the migrated record (see
[Writing migrated records](#writing-migrated-records)).

```bash
openmed migrate check stored/packet.json
openmed migrate check stored/packet.json --json
openmed migrate check stored/result.json --schema decision_result --to-version 1.1.0
openmed migrate check stored/span.json --write
```

The command identifies the record's schema id from its fields and reads its
version from `schema_version`. Pass `--schema SCHEMA_ID` for records that cannot
be identified by shape, and `--to-version VERSION` to stop at an earlier
version than the current one.

## Output

A record that needs migrating prints the field paths the migration adds,
moves, changes or drops, one line per registered step:

```text
migrate check: migratable (clinical_review_packet 1.0.0 -> 1.1.0, lossless)
  added: /compatibility_policy, /extensions, /transition_ids
  moved: none
  changed: /schema_version
  dropped: none
  step: 1.0.0 -> 1.1.0 (lossless)
dry run: no file was written
```

A current record prints `migrate check: current (<schema id> <version>)`.

A step that cannot carry every value forward is reported as lossy. A decision
result written by OpenMed 4.x, for example, has no policy receipt and none can
be issued for a past decision, so its step to the 5.0 result document adds a
`{"status": "not_recorded", "receipt_type": "decision"}` marker:

```text
migrate check: migratable (decision_result 1.2.0 -> 2.0.0, lossy)
  added: /receipt
  moved: none
  changed: /schema_version
  dropped: none
  step: 1.2.0 -> 2.0.0 (lossy)
dry run: no file was written
```

With `--json`, the [result envelope](result-envelope.md) `data` object holds
`status` (`current` or `migratable`), `schema_id`, `source_version`,
`target_version`, `lossy`, the `added`, `moved`, `changed` and `dropped` JSON
Pointer paths, per-step reports, counts, SHA-256 digests of the input and
migrated records, `unknown_span_evidence_keys` (see
[Stored spans](#stored-spans)), and the `dry_run` and `written` markers
(`dry_run: true` and `written: false` without `--write`). List indexes are
collapsed to `*`. Field values and the file path never appear in the output or
in error messages.

## Exit codes

| Exit code | When |
| ---: | --- |
| 0 | The record is current, or a migration path exists and the report was printed (and, with `--write`, the file was replaced). |
| 1 | A registered migrator failed on the record (`migration_migrator_failed`, `migration_migrator_output_invalid`, `migration_version_mismatch`), or `--write` could not replace the file (`record_write_failed`). |
| 2 | The file could not be read or parsed (`record_unreadable`, `record_too_large`, `record_invalid`), no unique migration path exists (`migration_unknown_schema`, `migration_ambiguous_schema`, `migration_no_path`, `migration_ambiguous_path`, `migration_invalid_record`, `migration_invalid_version`), or `--write` was refused (`migration_write_refused_lossy`, `record_write_refused`, `record_changed`). |

Errors name only the schema id and versions, for example
`Record migration refused (no_path) for clinical_review_packet from 1.0.0 to
9.0.0.` A failing migrator is reported by exception class name only.

## Limits

- The file must be a regular file holding one JSON object of at most 16 MiB.
  FIFOs, devices and directories are refused without being opened for reading.

## Writing migrated records {#writing-migrated-records}

`--write` replaces a file with its migrated records. It applies lossless
chains only: a lossy chain is refused by `check` and leaves the file
untouched in `records`. The new content goes to a temporary file in the same
directory (named `.openmed-migrate-*.tmp`, which record walks ignore), is
flushed to disk, gets the original file mode and is renamed over the
original, so a reader sees either the old file or the new one. A failure
removes the temporary file and keeps the original. If the file changed after
it was read, nothing is written (`record_changed`, or `file_changed` in
`records`).

- `check --write` writes the migrated record as indented JSON. It refuses a
  symlink or a file with more than one hard link (`record_write_refused`).
  A current record is left as it is.
- `records --write` rewrites a `.json` file (one record or an array) as
  indented JSON, and in a `.jsonl` file replaces only the rows that migrate,
  keeping every other row, blank line and line ending byte for byte. A file is
  replaced only when at least one of its records migrates and every record in
  it is current or migrates losslessly. Any other file is left untouched and
  counted under `write_skipped`: `lossy_records`, `unmigratable_records` (a
  `no_path` or `invalid` record), `symlinked_file` (links are never written
  through; a target inside the directory is migrated under its own name),
  `hard_linked_file`, `file_changed` or `write_failed`. Any `write_failed`
  makes the command exit `1`.

Running the same `--write` command again changes nothing: every record is
then current. Back up the directory first, and run your own privacy and
review gates on the result before sharing it.

## Stored spans (`span 1 -> 2`) {#stored-spans}

5.0 spans store `evidence` as a list of `EvidenceRef` locators. The built-in
`span` rule converts a stored 4.x (version 1) span losslessly:

- every 4.x `evidence` key except `refs` moves, with its value, to
  `metadata["detection"]`; a key that `metadata["detection"]` already holds
  with a different value stops the conversion (`migration_migrator_failed`);
- `evidence` becomes a list that starts with the span's own `text_span`
  locator (its `start`, `end` and `text_hash`; none for an empty range),
  followed by the 4.3 `refs` entries that differ from it;
- `schema_version` becomes `2`, and a null `policy_label` is filled from the
  canonical label, as 4.x readers did.

Spans are identified by shape (`doc_id`, `start`, `end`, `text_hash`,
`entity_type`, `canonical_label` and an integer `schema_version`). Evidence
keys outside the known detector keys (`rule`, `patterns_version`,
`custom_recognizer`, `structure_valid`, `validator`, `sources`, `threshold`)
still move, and both commands list them in `unknown_span_evidence_keys` by
name with the number of records that carried each, never their values. A key
name that is not a plain identifier is counted as `<unreportable>`.

```bash
openmed migrate records exports/spans/ --json     # count, report unknown keys
openmed migrate records exports/spans/ --write    # convert in place
```

The same conversion is available in Python as
`openmed.core.schemas.span.migrate_span_v1`. See the
[4.3 to 5.0 migration guide](../migration/4.3-to-5.0.md#migrate-span-evidence).

## Dry-running a directory with `openmed migrate records`

Before upgrading a deployment, count how many stored records each migration
touches without reading any of them into a report:

```bash
openmed migrate records exports/ --dry-run
openmed migrate records exports/ --dry-run --json
openmed migrate records exports/review-packets/ --dry-run --schema clinical_review_packet
```

The command is a dry run unless `--write` is given (`--dry-run` states it
explicitly; the two flags are mutually exclusive). It walks every `.json`
and `.jsonl` file under the directory. A `.json`
file holds one record or a JSON array of records; a `.jsonl` file holds one
record per line, and blank lines are skipped. Each record is identified (or
taken as `--schema`), its chain runs in memory, and the result is counted as
one of these outcomes:

| Outcome | Meaning |
| --- | --- |
| `current` | The record is already at its schema's current version. |
| `migratable` | A lossless chain reaches the current version. |
| `lossy` | A chain exists but at least one step is declared lossy. |
| `no_path` | The schema is unknown, or no unique chain reaches the current version. |
| `invalid` | The file or record could not be read, parsed or migrated. |

The report holds only counts: files scanned, invalid, ignored and written;
records per outcome; record counts grouped by schema id, version and outcome;
counts of controlled reason codes such as `symlink_outside_root`,
`file_too_large`, `line_too_long`, `record_invalid`, `unknown_schema` or
`migrator_failed`; `write_skipped` reasons; unknown span evidence key names
with counts; and the limits that applied. File names, paths, digests and
record values never appear.

```text
migrate records: dry run over 2 records in 2 files (no file was written)
  current: 1, migratable: 1, lossy: 0, no_path: 0, invalid: 0
  clinical_review_packet 1.0.0: migratable 1
  clinical_review_packet 1.1.0: current 1
```

The walk is bounded and never leaves the directory:

- Symlinks that resolve outside the directory, broken symlinks, FIFOs and
  devices are counted as `invalid` and never opened. Symlinks to files inside
  the directory are read once; directory symlinks are not followed.
- `--max-file-bytes` (default 64 MiB) and `--max-line-bytes` (default 1 MiB)
  count larger files and longer JSON Lines rows as `invalid` without parsing
  them.
- `--max-files` (default 10,000), `--max-records` (default 100,000) and a
  nesting depth of 32 directories stop the run with `records_limit_exceeded`
  (exit code 2), so a partial count is never reported as complete.

The command exits `0` once the walk completes, whatever the outcome counts,
`1` when `--write` could not replace a file, and `2` when the directory cannot
be read or a limit stops the run.

## Re-anchoring a pre-5.0 audit chain with `openmed migrate audit-chain`

OpenMed 5.0 records compliance, Part 11, privacy-gateway and re-identification
events in the core [tamper-evident audit chain](../security/tamper-evident-audit-log.md).
A 4.x compliance chain payload or a version 1 Part 11 export cannot be
extended, and rewriting it would destroy its tamper evidence. This command
starts a new unified chain that anchors it:

```bash
openmed migrate audit-chain stored/legacy-chain.json --output stored/audit-chain.json
openmed migrate audit-chain stored/part11-audit-trail.json --output stored/audit-chain.json --json
openmed audit verify-chain stored/audit-chain.json --legacy stored/legacy-chain.json
```

The command accepts a 4.x compliance payload (`{"genesis_hash": ...,
"records": [...]}`), a version 1 `openmed.part11-audit-trail` export, or a
report-only core chain (versions 1 and 2, which also keep working in 5.0
without migration). It:

1. Verifies the legacy document and refuses a broken one, naming the
   verification code and the sequence number at which it failed.
2. Writes `--output` as a new version 3 chain whose first entry is an
   `audit_chain.anchor` event: the legacy format and version, entry count,
   genesis and head hashes, the Part 11 trail hash when present, and the
   `sha256:` digest of the legacy file's exact bytes.
3. Leaves the legacy file untouched. It is opened read-only, and an existing
   `--output` file is never overwritten.

```text
migrate audit-chain: anchored openmed.compliance.audit (2 entries)
  legacy head: sha256:...
  legacy document: sha256:...
  new chain head: sha256:... (version 3)
the legacy file was not modified
```

With `--json`, the [result envelope](result-envelope.md) `data` object holds
`status: "anchored"`, `legacy_format`, `legacy_version`, `legacy_entry_count`,
`legacy_head_hash`, `legacy_document_hash`, `chain_version`,
`chain_head_hash`, `legacy_modified: false` and `written: true`. File paths and
record values never appear in the output or in error messages.

Keep the legacy file next to the new chain. `openmed audit verify-chain
NEW --legacy LEGACY` verifies both and checks every anchor field against the
legacy file, so a later edit, replacement or reformatting of the legacy file
fails with code `head_mismatch`.

| Exit code | When |
| ---: | --- |
| 0 | The legacy chain verified and the new chain was written. |
| 1 | The legacy chain failed verification (`legacy_chain_unverified`) or the new chain could not be written (`output_write_failed`). Nothing is written on failure. |
| 2 | The file could not be read (`record_unreadable`, `record_too_large`), is not UTF-8 JSON (`legacy_chain_unreadable`), is not a pre-5.0 audit chain (`legacy_chain_unrecognized`), or `--output` already exists (`output_exists`). |

The legacy file may be at most 256 MiB.

## Rewriting removed Python aliases with `openmed migrate code`

OpenMed 5.0 removes three Python aliases that 4.3 deprecated.
`openmed migrate code` rewrites them in your own source tree. It reads each
file without importing it, changes only the tokens of the alias, and keeps
comments, quoting, line endings, the declared encoding and any byte-order
mark as they were.

```bash
openmed migrate code src/ tests/          # print a unified diff, write nothing
openmed migrate code src/ tests/ --write  # replace each changed file atomically
openmed migrate code src/ --json          # value-free report of changes and findings
```

Each rule is named after its entry in the
[removals ledger](../migration/5.0-removals.json) and its section of the
[4.3 to 5.0 guide](../migration/4.3-to-5.0.md):

| Rule | Rewrites | Guide section |
| --- | --- | --- |
| `shift-dates-alias` | `shift_dates=True` becomes `method="shift_dates"` on `deidentify`, `adeidentify`, `openmed_deidentify`, `DocumentStreamDeidentifier`, `StreamingDeidentifier` and `PrivacyGatewayConfig`. `shift_dates=False` and `shift_dates=None` are dropped, as is `shift_dates=True` next to `method="shift_dates"`. | [Date shift boolean alias](../migration/4.3-to-5.0.md#date-shift-boolean-alias) |
| `fhir-bulk-module` | Imports, dotted references and module-path strings that name `openmed.interop.fhir_bulk` point at `openmed.interop.fhir.bulk`. | [FHIR Bulk import path](../migration/4.3-to-5.0.md#fhir-bulk-import-path) |
| `mcp-auth-config-alias` | The `auth_config` keyword of `create_mcp_server` becomes `authorization_config`. | [MCP authorization alias](../migration/4.3-to-5.0.md#mcp-auth-config-alias) |

```diff
--- src/app.py
+++ src/app.py
@@ -1,3 +1,3 @@
-from openmed.interop.fhir_bulk import deidentify_ndjson
+from openmed.interop.fhir.bulk import deidentify_ndjson

-result = openmed.deidentify(note, shift_dates=True, date_shift_days=30)
+result = openmed.deidentify(note, method="shift_dates", date_shift_days=30)
```

### Sites the codemod reports instead of rewriting

A rewrite that would need a guess is reported and left as it is. Each line
names the file, line, column, finding code and rule:

| Code | Why it is not rewritten |
| --- | --- |
| `shift_dates_dynamic` | `shift_dates` comes from a variable or expression rather than a literal `True`, `False` or `None`. |
| `shift_dates_method_conflict` | `shift_dates=True` sits next to another explicit method. 4.3 let the alias win, so decide which method the call needs. |
| `shift_dates_method_unknown` | The method may arrive through `*args` or `**kwargs`. |
| `shift_dates_false_with_shift_method` | `shift_dates=False` next to `method="shift_dates"`, which raised in 4.3. |
| `shift_dates_unknown_callee` | `shift_dates` is passed to a call the codemod does not recognise, such as `Pipeline.run` called on an instance, or `functools.partial`. |
| `positional_arguments_shifted` | `deidentify`, `adeidentify` or `openmed_deidentify` receives six or more positional arguments, or `PrivacyGatewayConfig` five or more. The parameters after `keep_year` moved one slot left in 5.0, so pass them by keyword. |
| `fhir_bulk_reference` | A reference to the removed FHIR Bulk module that has no safe rewrite, such as `from openmed.interop import fhir_bulk, openmrs` or `interop.fhir_bulk` after `from openmed import interop`. |
| `auth_config_conflict` | `auth_config` and `authorization_config` are both passed. Keep `authorization_config`. |
| `layout_not_rewritten` | A comment sits where the argument would be removed. |
| `rewrite_failed` | The rewritten file did not parse, so it was left unchanged. |

Calls are matched by name, so a function of your own called `deidentify`
that takes a `shift_dates` keyword is rewritten too. Review the diff before
you pass `--write`.

### Output, files and exit codes

Without `--write` the command prints a unified diff of each changed file, then
the reported sites and a summary line, and writes nothing. With `--write`
each changed file is written to a temporary file in the same directory and
moved over the original, keeping its permission bits. Files with reported
sites still get their unambiguous rewrites.

Directories are walked for `.py` and `.pyi` files. The walk skips hidden
directories (such as `.git` and `.venv`), `__pycache__`, `build`, `dist`,
`node_modules`, `site-packages` and `venv`. It does not follow or rewrite
symbolic links, and it skips files larger than 4 MiB or files that are not
valid Python, reporting each skip with a code.

The `--json` report lists counts per rule, every applied change and every
reported site with its path, line, column, rule and code, and the skipped
files. It never contains source text.

| Exit code | When |
| ---: | --- |
| 0 | Every alias site was rewritten (or would be, without `--write`), and nothing needs review. |
| 1 | At least one site needs review or a file could not be checked (`check_failed`), or a rewritten file could not be written (`write_failed`). |
| 2 | A path does not exist (`path_not_found`) or no path was given. |
