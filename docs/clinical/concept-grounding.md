# Concept grounding and interoperability export

OpenMed can ground extracted clinical spans to standard vocabulary concepts and
convert the selected codes into deterministic FHIR R4 resources or in-memory
OMOP CDM v5.4 tables. The output is assistive: it requires qualified review and
must not be used as an autonomous diagnosis, treatment, billing, or coding
decision.

## Ground free vocabularies

The canonical API is available from `openmed.clinical.grounding`:

```python
from openmed.clinical.grounding import VocabLoader, ground

spans = [
    {
        "text": "type 2 diabetes",
        "start": 12,
        "end": 27,
        "label": "condition",
        "source_language": "en",
    }
]

grounded = ground(
    spans,
    systems=["rxnorm", "icd10cm", "loinc", "hpo"],
    loader=VocabLoader(local_only=True),
)
```

`ground()` returns one `GroundedSpan` for every input span, including
abstentions. Each result preserves source offsets, assertion context, source
language, candidate provenance, a `codes` mapping, an optional UMLS `cui`, and
the highest selected `score`. It selects at most one candidate per requested
system after the existing sparse/dense retrieval and context-aware reranking
stage.

`VocabLoader` supports RxNorm, ICD-10-CM, LOINC, HPO, and MeSH. For predictable
offline operation, pre-stage normalized vocabulary artifacts and use
`local_only=True`. A download is attempted only when local-only mode is off and
a source has an expected SHA-256; checksum-free downloads are refused.

## Load a local RxNorm release

NLM-normalized RxNorm atoms (`SAB=RXNORM`) are redistributable, but
full releases may include atoms subject to other source licenses. Release
files are not bundled with OpenMed. Obtain a release from the [NLM RxNorm distribution](https://www.nlm.nih.gov/research/umls/rxnorm/),
keep the downloaded archive or its unpacked files under the terms of that
distribution, and pass the local path to the TTY-aware loader:

```python
from openmed.clinical.grounding import RxNormLoader

rxnorm = RxNormLoader("/srv/vocab/rxnorm")
matches = rxnorm.resolve("Tylenol 500 MG Oral Tablet", tty="SBD")
match = matches[0]
assert match.code == match.metadata["ingredient_rxcui"]
print(match.metadata["tty"], match.metadata["normalized_ingredient"])
```

The path may be an unpacked release directory containing `RXNCONSO.RRF` and,
when available, `RXNREL.RRF` and `RXNSAT.RRF`; a release archive and small
caller-created CSV/JSON/JSONL/TSV projections are also accepted. Product and brand
records roll up through local relationship rows to an ingredient RXCUI, while
TTY filtering falls back in a documented deterministic order when a requested
term type is absent (the default preference is `SBD`, `SCD`, `BN`, `IN`, `PIN`,
then `MIN`). Dose-form relationships are exposed in
`match.metadata["dose_form"]`. Loading is local-only and performs no network
request; no RxNorm rows are stored in the repository.

The default source allowlist is only `RXNORM`. A projection without a `sab`
column is treated as normalized RxNorm for compatibility; an explicit empty
or invalid SAB is excluded. `rxnorm.provenance["excluded_rows_by_source"]`
reports source abbreviations and excluded atom counts only (unknown sources
are grouped under `UNKNOWN`). Language and obsolete-row filtering remains
unchanged. To load another source, explicitly list the allowed SAB values
in `allowed_sources`, including `RXNORM` if needed, and obtain your own
license for every additional source. The loader and its `get_index()`
result are marked restricted even before those sources are parsed.
The free-vocabulary registry rejects such loaders; the terminology snapshot
cache refuses to persist a restricted index unless its caller explicitly
configures `allow_restricted=True`. When looking up a restricted cached
release, pass `restricted=True`; a bound `loader.get_index` builder also
carries its source policy when used with `load_or_build`.

## Restricted vocabularies

UMLS and SNOMED CT content is never bundled or downloaded. Activating either
system requires an explicit, caller-owned local normalized CSV, TSV, or JSONL
alias table and an explicit user license key:

```python
from openmed.clinical.grounding import UserKeyVocabularyLoader, ground

umls = UserKeyVocabularyLoader(
    "umls",
    "/licensed/local/umls_aliases.tsv",
    license_key="caller-supplied-proof",
)
grounded = ground(
    [{"text": "example finding", "start": 0, "end": 15}],
    systems=["umls"],
    restricted_loaders={"umls": umls},
)
```

The key is validated and immediately discarded: it is not retained, logged,
serialized, read from environment variables, or sent over a network. The alias
table remains local. Callers remain responsible for UMLS and SNOMED CT license
terms. CPT remains user-provided only; no CPT content is shipped.

## Resolve OMOP concepts from Athena

OMOP standard concept IDs can be resolved from a caller-supplied Athena release.
Download and extract the release yourself, then pass the local directory (or a
path to one of its files) to `AthenaResolver`:

```python
from openmed.clinical.grounding import AthenaResolver

resolver = AthenaResolver("/local/athena-export")
concept_id = resolver.resolve("RxNorm", "SYNTHETIC-SOURCE-CODE")
concept = resolver.lookup("RxNorm", "SYNTHETIC-SOURCE-CODE")

assert concept is not None
assert concept_id == concept.concept_id
print(resolver.vocabulary_version, resolver.reproducibility_hash)
```

The directory must contain `CONCEPT.csv`, `CONCEPT_RELATIONSHIP.csv`, and
`VOCABULARY.csv`. Resolution follows active `Maps to` relationships and returns
`0` for an absent or unmapped source. The returned concept metadata includes
the concept name, OMOP domain, vocabulary, and standard-concept flag. The
loaded vocabulary version and a stable `sha256:` reproducibility hash are
available for manifests and exports.

Athena content is never bundled or downloaded by OpenMed. `CPT4` rows are
excluded by default because the vocabulary is restricted; a user with the
applicable rights may opt in only for their own local bundle with
`AthenaResolver("/licensed/athena-export", include_cpt4=True)`. Setting
`OPENMED_OFFLINE=1` is supported and keeps resolution on the supplied local
files.

## Export FHIR R4 and OMOP CDM v5.4

```python
from openmed.clinical.exporters import to_fhir, to_omop

bundle = to_fhir(
    grounded,
    subject_reference="Patient/local-subject",
    doc_id="local-document",
)

tables = to_omop(
    grounded,
    document_text="example finding",
    document_id="local-document",
    person_id="local-subject",
    concept_resolver={("UMLS", "C0000000"): 123456},
)
```

`to_fhir()` emits Condition, MedicationStatement, Observation, and Procedure
resources. Iterable input produces a transaction Bundle. Assertion context is
preserved in resource status: refuted and hypothetical findings are never
silently emitted as present findings, and non-patient findings are excluded.
Grounding confidence remains on the source `GroundedSpan`; implementation-only
score fields and unresolved custom extensions are excluded from strict R4
resources. Vocabulary version provenance remains in the standard
`Coding.version` field.

`to_omop()` emits `condition_occurrence`, `drug_exposure`, `measurement`, and
`procedure_occurrence`, with supporting person, visit, note, NOTE_NLP, concept,
and source-to-concept rows. Supply an Athena resolver to populate standard
`*_concept_id` values. An unmapped source remains `concept_id=0` with its source
system, code, and text retained; OpenMed never invents an Athena concept ID.
Pass `table="measurement"` or `table="procedure_occurrence"` to return exact
CDM v5.4 row dictionaries for one table. Measurement rows retain caller-supplied
numeric values, units, and reference ranges from grounded span metadata.
The `visit_occurrence` and `observation_period` routes add deterministic
encounter context and date bounds. The `note_nlp` route retains source offsets
and assertion axes in the standard OHDSI term fields; its default `nlp_system`
is `openmed` and it never substitutes the current clock for a missing NLP date.
`achilles_smoke_check()` provides a deterministic offline structural preflight.
A full OHDSI ACHILLES run still requires a deployed CDM database.

CI runs the committed synthetic round trip through the official HL7 FHIR R4
validator and the offline OMOP smoke checks. It also builds a wheel and rejects
restricted UMLS, SNOMED, or CPT vocabulary data paths.

## Run incremental OMOP loads

Use a caller-supplied Athena export and optional Usagi mapping when source spans
still need standard-concept and domain resolution. The router's decision is
authoritative, so an unverified `concept_id` carried by an input span cannot
bypass the local vocabulary lookup:

```python
from openmed.interop.omop import VocabularyRouter, load_grounded_jsonl

router = VocabularyRouter.from_athena(
    "/local/athena-export",
    "/local/usagi-mapping.csv",
    vocabulary_version="caller-supplied-release",
)
tables = load_grounded_jsonl("grounded.jsonl", vocabulary_router=router)
```

Mapped target and source concepts are copied from the supplied Athena index into
the loader-owned CONCEPT subset. Each SOURCE_TO_CONCEPT_MAP row retains its
source code, source concept, target concept, target vocabulary, and vocabulary
version. A missing match remains source-only with target `concept_id=0`.

The OMOP writers use idempotent append mode by default. A rerun with the same
deterministic rows does not create duplicates and does not remove data already
in the target. Use replace-by-note mode when the incoming batch is the complete,
authoritative extraction result for each source note hash in that batch:

```python
from openmed.interop.omop import load_grounded_jsonl, write_omop_sqlite


def refresh_quality_profiles(event):
    quality_queue.enqueue(event.changed_note_hashes)


def refresh_cohort_queries(event):
    cohort_cache.invalidate(event.changed_note_hashes)


tables = load_grounded_jsonl("grounded.jsonl", mode="replace_by_note")
write_omop_sqlite(
    tables,
    "local-cdm.sqlite",
    mode="replace_by_note",
    downstream_consumers=(refresh_quality_profiles, refresh_cohort_queries),
)
```

Replace-by-note removes and reloads NOTE, NOTE_NLP, domain, and
SOURCE_TO_CONCEPT_MAP rows for the incoming hashes. It preserves rows belonging
to omitted note hashes and shared PERSON, VISIT_OCCURRENCE, and CONCEPT rows. An
incoming note with fewer spans therefore removes stale derived rows without
disturbing unrelated notes. The same behavior is available for DuckDB and
Parquet and from the CLI with `openmed omop load --mode replace-by-note`.

When note text is unchanged but extraction results are regenerated, its
content-derived hash remains stable. If a caller supplies `source_note_hash`, it
must be a stable, privacy-safe digest for that logical source note; do not use a
plaintext document or patient identifier. Every downstream callback runs only
after its writer succeeds and receives an `OmopLoadEvent` containing the mode,
changed hashes, and incoming row counts. It receives no note text, lexical
variants, document identifiers, or patient identifiers. Callback failures occur
after persistence and should be retried independently by the integration.

## Deploy and validate the Postgres table subset

`emit_postgres_ddl()` returns one deterministic PostgreSQL script covering every
table owned by the grounded-note loader. The script contains schema only: it
does not bundle vocabulary rows or require a Java or OHDSI runtime. Apply it
with the PostgreSQL deployment mechanism used by your environment before
loading rows:

```python
from pathlib import Path

from openmed.interop.omop import emit_postgres_ddl

Path("openmed-omop-v5.4.sql").write_text(emit_postgres_ddl(), encoding="utf-8")
```

After loading, `validate_omop_database_report(connection)` checks concept
references, NOTE_NLP offsets, and reciprocal NOTE_NLP-to-domain reachability.
Its serializable form contains only a total plus counts by table and reason, so
it is suitable for logs and deployment diagnostics without exposing note text,
lexical variants, document identifiers, patient identifiers, or row keys:

```python
from openmed.interop.omop import validate_omop_database_report

report = validate_omop_database_report(connection)
assert report.is_valid, report.to_dict()
```

## Linking evaluation

`evaluate_medmentions_st21pv()` accepts a caller-created JSONL projection with
`mention`/`text` and `cui`/`expected_cui`, plus a callback backed by the
caller's licensed local UMLS index. It emits a `BenchmarkReport` containing
top-1 accuracy, top-k accuracy, abstention rate, the required `0.55` floor, and
the `0.70` target. The report contains aggregate metrics and license metadata,
not mention text or controlled terminology rows.

```python
from openmed.eval.medmentions_linking import evaluate_medmentions_st21pv

report = evaluate_medmentions_st21pv(
    "/licensed/local/medmentions-st21pv.jsonl",
    provider=local_umls_candidates,
)
assert report.metrics["passed"]
```

No MedMentions or UMLS corpus is committed, and the synthetic test score is not
presented as a MedMentions result. Run the evaluator in the licensed environment
to create the authoritative report. The documented path from the sparse
matcher baseline toward the target is to union a local SapBERT-class dense
index with sparse candidates, apply the context-aware reranker, and calibrate
on a held-out split. NCBI Disease and BC5CDR remain available through the public
biomedical NER evaluation adapter.
