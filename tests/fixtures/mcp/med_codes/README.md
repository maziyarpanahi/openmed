# med-codes fixtures

`icd10cm_projection.csv` is a hand-written ICD-10-CM projection in the CSV
layout `openmed-med-codes --vocabulary icd10cm=PATH` accepts: `code`,
`description`, `billable` and `|`-separated `synonyms`. It lists a handful of
public code strings with short displays chosen for the tests. It is not a CMS
release, contains no patient data and must stay small; parents are derived
from the code prefixes.
