# Risk Regression Fixture Format

The JSONL files in this directory are synthetic-only release-gate fixtures.
Each file begins with one `meta` row:

```json
{"kind":"meta","version":1,"suite":"negation_traps"}
```

Case rows for `negation_traps.jsonl` contain:

- `kind`: `case`
- `case_id`: stable fixture identifier
- `synthetic`: must be `true`
- `text`: synthetic clinical note text
- `spans`: detector spans represented as `{ "label": "...", "text": "..." }`
- `expected`: committed risk expectations

Record rows for `quasi_identifier_uniqueness.jsonl` contain:

- `kind`: `record`
- `record_id`: stable fixture identifier
- quasi-identifier fields consumed by `openmed.risk.risk_report`

Note rows for `text_quasi_identifiers_v1.jsonl` contain:

- `kind`: `note`
- `note_id`: stable fixture identifier
- `synthetic`: must be `true`
- `text`: synthetic free-text note. Span offsets are Python `str` indexes,
  so `text[start:end]` is the span surface.
- `spans`: one object per quasi-identifier, with `start`, `end`, `label`,
  `text`, and `generalized`
- `expected`: the generalized tabular row those spans should produce

The meta row is marked `"synthetic": true` and names the generalization
rules. Each note has one span for `AGE`, `DATE`, `ZIPCODE`, `LOCATION`, and
`OCCUPATION`, in that order. `label` is the canonical name from
`openmed.core.labels` and must pass `is_recognized_label`. `expected` uses
`age`, `date`, `zipcode`, `location`, and `occupation`, and each field equals
that span's `generalized` value.

- `AGE` (`ten_year_band_or_90_plus`): span text is an integer age. Ages below
  90 become a ten-year band such as `70-79`. Ages 90 and above become `90+`.
- `DATE` (`year`): span text is `YYYY-MM-DD`. The generalized value is the
  four-digit year.
- `ZIPCODE` (`zip3_star_star`): span text is five digits. The generalized
  value keeps the first three digits and appends `**`. Prefixes listed in
  meta `small_zip3` (committed value: `000`) become `000**`.
- `LOCATION` (`region_after_comma`): span text is `Place, REGION`. The
  generalized value is the trimmed token after the comma.
- `OCCUPATION` (`broad_category`): span text is a fictional job title. The
  generalized value is the matching `occupation_categories` entry on the meta
  row, compared with `str.casefold`.

`openmed.risk.text_qi_bridge` maps these spans to matching values under its
own column names (`age_band`, `year`, `zip3`, `region`, `occupation_group`):
ZIP3 without the `**` suffix, and lower-case region and occupation codes from
its policy lookups. It bands ages of 90 and above by width rather than
top-coding them. `test_fixture_feeds_the_text_qi_bridge` checks that
agreement whenever the bridge is installed.

Record rows for `successive_releases_v1.jsonl` contain:

- `kind`: `record`
- `record_id`: stable fixture identifier
- `synthetic`: must be `true`
- `release`: `release_1` or `release_2`
- `privacy_unit_id`: opaque key naming the same synthetic unit in both
  releases; it is not a quasi-identifier
- `age_band` and `area`: the quasi-identifiers, generalized differently in
  each release (`release_1` uses ten-year age bands and a town, `release_2`
  uses five-year age bands and a district)

The meta row names `quasi_identifiers` and `privacy_unit_column`, and commits
the expectations under `expected`. Each release has 24 rows. Running
`openmed.risk.kanon_report` on one release alone gives `k` 3 for `release_1`
and `k` 2 for `release_2`.

Expected intersection result for later composition tests: joining the two
releases on `privacy_unit_id` and combining both releases' quasi-identifiers
gives `k` 1. Units `pu-03`, `pu-04` and `pu-21` each end up alone in their
equivalence class, even though neither release isolates them by itself.
`successive_releases_v1.jsonl` does not score composition; it only fixes the
known example.

`openmed.risk.release_composition.assess_release_composition` links releases
only through keyed unit tokens, so composition tests first replace
`privacy_unit_id` with an HMAC token. The readable ids return
`missing_linking_key` and `not_assessed`, never a pass.

The suites intentionally avoid gated corpus rows and controlled-vocabulary
payloads. Future grounding/context work can extend negation-trap rows with
condition assertions while keeping the existing leakage fields stable.
