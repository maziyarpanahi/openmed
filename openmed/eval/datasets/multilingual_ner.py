"""DUA-respecting multilingual clinical NER benchmark loaders.

PharmaCoNER, CANTEMIST, DEFT, CMeEE, CHIP-CDN, and IMCS-V2-NER are external
benchmark corpora. This module never downloads, vendors, or discovers those
records automatically. Callers must pass an explicit local path that they are
allowed to use. The small fixtures committed with OpenMed are synthetic smoke
inputs only and can be loaded by tests with ``allow_repo_path=True``.

Benchmarks whose native release shape is not already a text-plus-spans row can
supply a ``row_adapter`` to ``load_multilingual_ner_benchmark``. The adapter
normalizes one raw source row into the shared row shape before span decoding,
which keeps the license boundary, offset validation, and canonical label
mapping identical for every registered task shape.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from openmed.core.labels import (
    AGE,
    BODY_SITE,
    CANONICAL_LABELS,
    CMEEE_LABEL_TO_CANONICAL,
    CONDITION,
    DATE,
    DEVICE_IDENTIFIER,
    EMAIL,
    GENDER,
    ID_NUM,
    IP_ADDRESS,
    LAB_TEST,
    LOCATION,
    MEDICATION,
    MICROORGANISM,
    OCCUPATION,
    ORGANIZATION,
    OTHER,
    PERSON,
    PHONE,
    PROCEDURE,
    STREET_ADDRESS,
    URL,
    normalize_label,
)
from openmed.eval.datasets.dua_stubs import DUACredentialRequired
from openmed.eval.harness import BenchmarkFixture
from openmed.eval.metrics import EvalSpan

MULTILINGUAL_NER = "multilingual-clinical-ner"
PHARMACONER = "pharmaconer"
CANTEMIST = "cantemist"
DEFT = "deft"
CMEEE = "cmeee"
CHIP_CDN = "chip-cdn"
IMCS_V2_NER = "imcs-v2-ner"
NAAMAPADAM = "naamapadam"
MEDDOCAN = "meddocan"
DEFAULT_SPLIT = "test"

MULTILINGUAL_NER_BENCHMARKS: tuple[str, ...] = (
    PHARMACONER,
    CANTEMIST,
    DEFT,
    CMEEE,
)

#: Normalizes one raw source row into the shared text-plus-spans row shape.
RowAdapter = Callable[[Mapping[str, Any]], Mapping[str, Any]]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ROW_EXTENSIONS = {".json", ".jsonl", ".ndjson"}
_CONLL_EXTENSIONS = {".bio", ".conll", ".iob", ".tsv"}


class MultilingualNerCorpusRequired(DUACredentialRequired):
    """Raised when a multilingual benchmark is requested without local data."""


@dataclass(frozen=True)
class LabelMappingResult:
    """Canonical label mapping for one benchmark source label."""

    source_label: str
    canonical_label: str
    mapped: bool

    def to_dict(self) -> dict[str, str | bool]:
        return {
            "canonical_label": self.canonical_label,
            "mapped": self.mapped,
            "source_label": self.source_label,
        }


@dataclass(frozen=True)
class MultilingualNerSource:
    """Configuration for one user-supplied multilingual NER benchmark."""

    benchmark: str
    display_name: str
    language: str
    label_mapping: Mapping[str, str]
    source_url: str = ""
    access_note: str = "requires explicit local corpus path"

    def to_dict(self) -> dict[str, Any]:
        return {
            "access_note": self.access_note,
            "benchmark": self.benchmark,
            "display_name": self.display_name,
            "label_mapping": dict(sorted(self.label_mapping.items())),
            "language": self.language,
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class MultilingualNerSpan:
    """One source mention mapped into the OpenMed eval span schema."""

    start: int
    end: int
    source_label: str
    canonical_label: str
    text: str
    mapped: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_eval_span(self, *, benchmark: str, language: str) -> EvalSpan:
        # An unknown MEDDOCAN label may contain a misplaced identifier.
        source_label = (
            _text_hash(self.source_label)
            if benchmark == MEDDOCAN and not self.mapped
            else self.source_label
        )
        return EvalSpan(
            start=self.start,
            end=self.end,
            label=self.canonical_label,
            text=self.text,
            language=language,
            metadata={
                **dict(self.metadata),
                "benchmark": benchmark,
                "canonical_label": self.canonical_label,
                "source_label": source_label,
                "unmapped_label": not self.mapped,
            },
        )


@dataclass(frozen=True)
class MultilingualNerRecord:
    """One benchmark document or sentence after normalization."""

    record_id: str
    benchmark: str
    text: str
    spans: tuple[MultilingualNerSpan, ...]
    split: str = DEFAULT_SPLIT
    language: str = "en"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_benchmark_fixture(self) -> BenchmarkFixture:
        source = source_for(self.benchmark)
        suite = str(self.metadata.get("suite") or MULTILINGUAL_NER)
        gold_spans = tuple(
            span.to_eval_span(benchmark=self.benchmark, language=self.language)
            for span in self.spans
        )
        unmapped = tuple(
            sorted(
                {
                    span.metadata["source_label"]
                    for span in gold_spans
                    if span.metadata["unmapped_label"]
                }
            )
        )
        if self.benchmark == MEDDOCAN:
            # Native subtypes can describe the same canonical gold span.
            gold_spans = tuple(
                {
                    (span.start, span.end, span.label): span for span in gold_spans
                }.values()
            )
        return BenchmarkFixture(
            fixture_id=self.record_id,
            text=self.text,
            gold_spans=gold_spans,
            language=self.language,
            metadata={
                **dict(self.metadata),
                "benchmark": self.benchmark,
                "dataset": self.benchmark,
                "display_name": source.display_name,
                "language": self.language,
                "split": self.split,
                "suite": suite,
                "task": "deidentification"
                if self.benchmark == MEDDOCAN
                else "clinical_ner",
                "text_hash": _text_hash(self.text),
                "unmapped_labels": unmapped,
            },
        )


@dataclass(frozen=True)
class MultilingualNerLoadResult:
    """Loaded split for one multilingual benchmark."""

    benchmark: str
    records: tuple[MultilingualNerRecord, ...]
    split: str
    source_path: str
    unmapped_labels: tuple[str, ...] = ()

    def to_benchmark_fixtures(self) -> list[BenchmarkFixture]:
        return [record.to_benchmark_fixture() for record in self.records]

    @property
    def fixture_count(self) -> int:
        return len(self.records)


MULTILINGUAL_NER_SOURCES: Mapping[str, MultilingualNerSource] = {
    PHARMACONER: MultilingualNerSource(
        benchmark=PHARMACONER,
        display_name="PharmaCoNER",
        language="es",
        source_url="https://temu.bsc.es/pharmaconer/",
        label_mapping={
            "normalizables": MEDICATION,
            "no_normalizables": MEDICATION,
            "non_normalizables": MEDICATION,
            "proteinas": OTHER,
            "protein": OTHER,
            "unclear": OTHER,
            "medication": MEDICATION,
            "drug": MEDICATION,
            "chemical": MEDICATION,
        },
    ),
    CANTEMIST: MultilingualNerSource(
        benchmark=CANTEMIST,
        display_name="CANTEMIST",
        language="es",
        source_url="https://temu.bsc.es/cantemist/",
        label_mapping={
            "morphology_neoplasm": CONDITION,
            "neoplasm": CONDITION,
            "tumor": CONDITION,
            "tumour": CONDITION,
            "condition": CONDITION,
            "cancer": CONDITION,
            "morfologia_neoplasia": CONDITION,
        },
    ),
    DEFT: MultilingualNerSource(
        benchmark=DEFT,
        display_name="DEFT",
        language="fr",
        source_url="https://deft.lisn.upsaclay.fr/",
        label_mapping={
            "anatomie": BODY_SITE,
            "anatomy": BODY_SITE,
            "body_site": BODY_SITE,
            "dose": OTHER,
            "examen": LAB_TEST,
            "exam": LAB_TEST,
            "laboratory": LAB_TEST,
            "lab_test": LAB_TEST,
            "medicament": MEDICATION,
            "medication": MEDICATION,
            "pathologie": CONDITION,
            "problem": CONDITION,
            "procedure": PROCEDURE,
            "signe": CONDITION,
            "sign": CONDITION,
            "symptom": CONDITION,
            "traitement": PROCEDURE,
            "treatment": PROCEDURE,
        },
    ),
    CMEEE: MultilingualNerSource(
        benchmark=CMEEE,
        display_name="CMeEE",
        language="zh",
        source_url="https://tianchi.aliyun.com/dataset/95414",
        label_mapping={
            **CMEEE_LABEL_TO_CANONICAL,
        },
    ),
    CHIP_CDN: MultilingualNerSource(
        benchmark=CHIP_CDN,
        display_name="CHIP-CDN",
        language="zh",
        source_url="https://tianchi.aliyun.com/dataset/95414",
        access_note="requires an authorized local CBLUE corpus path",
        label_mapping={
            "dis": CONDITION,
            "diagnosis": CONDITION,
            "diagnostic_term": CONDITION,
            "condition": CONDITION,
        },
    ),
    IMCS_V2_NER: MultilingualNerSource(
        benchmark=IMCS_V2_NER,
        display_name="IMCS-V2-NER",
        language="zh",
        source_url="https://tianchi.aliyun.com/dataset/95414",
        access_note="requires an authorized local CBLUE corpus path",
        label_mapping={
            "symptom": CONDITION,
            "drug": MEDICATION,
            "drug_category": MEDICATION,
            "medical_examination": LAB_TEST,
            "operation": PROCEDURE,
        },
    ),
    MEDDOCAN: MultilingualNerSource(
        benchmark=MEDDOCAN,
        display_name="MEDDOCAN",
        language="es",
        source_url="https://doi.org/10.5281/zenodo.4279323",
        access_note="requires an explicit local MEDDOCAN BRAT directory",
        # Released labels and guideline spellings (https://doi.org/10.5281/zenodo.4279338).
        label_mapping={
            "calle": STREET_ADDRESS,
            "centro_salud": ORGANIZATION,
            "correo": EMAIL,
            "correo_electronico": EMAIL,
            "direc_prot_internet": IP_ADDRESS,
            "edad_sujeto_asistencia": AGE,
            "familiares_sujeto_asistencia": PERSON,
            "fechas": DATE,
            "hospital": ORGANIZATION,
            "id_aseguramiento": ID_NUM,
            "id_centro_de_salud": ID_NUM,
            "id_contacto_asistencial": ID_NUM,
            "id_empleo_personal_sanitario": ID_NUM,
            "id_sujeto_asistencia": ID_NUM,
            "id_titulacion_personal_sanitario": ID_NUM,
            "identif_biometricos": ID_NUM,
            "identif_dispositivos_nrserie": DEVICE_IDENTIFIER,
            # This source label covers both vehicle serial numbers and plates.
            "identif_vehiculos_nrserie_placas": ID_NUM,
            "institucion": ORGANIZATION,
            "nombre_personal_sanitario": PERSON,
            "nombre_sujeto_asistencia": PERSON,
            "numero_benef_plan_salud": ID_NUM,
            "numero_fax": PHONE,
            "numero_identif": ID_NUM,
            "numero_telefono": PHONE,
            "otro_numero_identif": ID_NUM,
            "otros_sujeto_asistencia": OTHER,
            "pais": LOCATION,
            "profesion": OCCUPATION,
            "sexo_sujeto_asistencia": GENDER,
            "territorio": LOCATION,
            "url_web": URL,
        },
    ),
    NAAMAPADAM: MultilingualNerSource(
        benchmark=NAAMAPADAM,
        display_name="Naamapadam / IndicGLUE NER",
        language="hi",
        source_url="https://huggingface.co/datasets/ai4bharat/naamapadam",
        access_note="loaded by reference from an explicit local corpus path",
        label_mapping={
            "loc": LOCATION,
            "location": LOCATION,
            "org": ORGANIZATION,
            "organization": ORGANIZATION,
            "organisation": ORGANIZATION,
            "per": PERSON,
            "person": PERSON,
        },
    ),
}


def source_for(benchmark: str) -> MultilingualNerSource:
    """Return the source descriptor for *benchmark*."""

    key = _benchmark_key(benchmark)
    try:
        return MULTILINGUAL_NER_SOURCES[key]
    except KeyError as exc:
        allowed = ", ".join(sorted(MULTILINGUAL_NER_SOURCES))
        raise ValueError(
            f"unknown multilingual NER benchmark {benchmark!r}: {allowed}"
        ) from exc


def multilingual_ner_suite_metadata(
    *,
    benchmarks: Sequence[str] = MULTILINGUAL_NER_BENCHMARKS,
    split: str = DEFAULT_SPLIT,
) -> dict[str, Any]:
    """Return PHI-free metadata for the multilingual clinical NER suite."""

    sources = [source_for(benchmark) for benchmark in benchmarks]
    return {
        "benchmarks": [source.benchmark for source in sources],
        "dua_boundary": (
            "OpenMed ships only loaders and synthetic smoke fixtures. Real "
            "benchmark records must be supplied through explicit local paths."
        ),
        "label_mapping": {
            source.benchmark: dict(sorted(source.label_mapping.items()))
            for source in sources
        },
        "languages": {source.benchmark: source.language for source in sources},
        "redistribution": "no licensed benchmark corpus text is bundled",
        "sources": {source.benchmark: source.to_dict() for source in sources},
        "split": split,
        "suite": MULTILINGUAL_NER,
        "task": "clinical_ner",
    }


def map_multilingual_ner_label(
    benchmark: str,
    label: str,
) -> LabelMappingResult:
    """Map a benchmark label to OpenMed's canonical clinical label set.

    Unknown labels are surfaced as unmapped and retained as ``OTHER`` rather
    than being silently dropped.
    """

    source = source_for(benchmark)
    source_label = str(label or OTHER)
    if source.benchmark == MEDDOCAN:
        # Fold accents but keep other letters so unknown codes cannot alias a
        # known label simply by removing their non-ASCII characters.
        key = "".join(
            char
            for char in unicodedata.normalize("NFD", source_label.strip().lower())
            if not unicodedata.combining(char)
        )
    else:
        key = _label_key(source_label)
    canonical = source.label_mapping.get(key)
    mapped = canonical is not None
    if canonical is None and source.benchmark != MEDDOCAN:
        normalized = normalize_label(source_label, lang=source.language)
        if normalized in CANONICAL_LABELS and normalized != OTHER:
            canonical = normalized
            mapped = True
        else:
            canonical = OTHER
    if canonical is None:
        canonical = OTHER
    if canonical not in CANONICAL_LABELS:
        raise RuntimeError(
            f"{source.benchmark} label {source_label!r} maps to "
            f"non-canonical label {canonical!r}"
        )
    return LabelMappingResult(
        source_label=source_label,
        canonical_label=canonical,
        mapped=mapped,
    )


def load_multilingual_ner_benchmark(
    benchmark: str,
    path: str | Path | None = None,
    *,
    split: str = DEFAULT_SPLIT,
    allow_repo_path: bool = False,
    row_adapter: RowAdapter | None = None,
) -> MultilingualNerLoadResult:
    """Load one user-supplied multilingual benchmark split.

    Args:
        benchmark: A registered benchmark key, for example ``pharmaconer``,
            ``cantemist``, ``deft``, ``cmeee``, ``chip-cdn``, or
            ``imcs-v2-ner``.
        path: Explicit local file or directory containing records in a common
            JSON/JSONL, BRAT standoff, or BIO/CoNLL token-label shape.
        split: Split label to attach to fixture metadata.
        allow_repo_path: Internal test escape hatch for committed synthetic
            smoke fixtures. Keep this false for real benchmark paths.
        row_adapter: Optional normalizer applied to every raw source row
            before span decoding. Task shapes whose native release layout is
            not already text-plus-spans supply one here so that offset
            validation and canonical label mapping stay shared.

    Raises:
        MultilingualNerCorpusRequired: If no path is supplied, the path is
            absent, or a repository-internal path is passed without the
            explicit synthetic-fixture override.
    """

    source = source_for(benchmark)
    if source.benchmark == MEDDOCAN:
        if row_adapter is not None:
            raise ValueError("MEDDOCAN requires its native BRAT adapter")
        from openmed.eval.datasets.meddocan import load_meddocan

        return load_meddocan(path, split=split, allow_repo_path=allow_repo_path)
    root = _resolve_local_source(
        source.benchmark,
        path,
        allow_repo_path=allow_repo_path,
    )
    rows: Iterable[Mapping[str, Any]] = _load_rows(root)
    if row_adapter is not None:
        rows = [row_adapter(row) for row in rows]
    records = tuple(
        _record_from_row(source, row, index, split=split, source_path=root)
        for index, row in enumerate(rows)
    )
    unmapped = tuple(
        sorted(
            {
                span.source_label
                for record in records
                for span in record.spans
                if not span.mapped
            }
        )
    )
    return MultilingualNerLoadResult(
        benchmark=source.benchmark,
        records=records,
        split=split,
        source_path=str(root),
        unmapped_labels=unmapped,
    )


def load_multilingual_ner_fixtures(
    paths: Mapping[str, str | Path] | str | Path | None = None,
    *,
    benchmarks: Sequence[str] = MULTILINGUAL_NER_BENCHMARKS,
    split: str = DEFAULT_SPLIT,
    allow_repo_path: bool = False,
) -> list[BenchmarkFixture]:
    """Load configured multilingual benchmarks as harness fixtures."""

    fixtures: list[BenchmarkFixture] = []
    for benchmark in benchmarks:
        benchmark_path = _path_for_benchmark(paths, benchmark)
        result = load_multilingual_ner_benchmark(
            benchmark,
            benchmark_path,
            split=split,
            allow_repo_path=allow_repo_path,
        )
        fixtures.extend(result.to_benchmark_fixtures())
    _validate_unique_ids(fixtures)
    return fixtures


def _resolve_local_source(
    benchmark: str,
    path: str | Path | None,
    *,
    allow_repo_path: bool,
) -> Path:
    if path is None:
        raise MultilingualNerCorpusRequired(
            f"{benchmark} requires an explicit local corpus path; OpenMed "
            "does not bundle licensed benchmark records"
        )
    root = Path(path).expanduser()
    if not root.exists():
        raise MultilingualNerCorpusRequired(
            f"{benchmark} local corpus path does not exist: {root}"
        )
    resolved = root.resolve()
    if not allow_repo_path and _is_relative_to(resolved, _REPO_ROOT):
        raise MultilingualNerCorpusRequired(
            f"{benchmark} local corpus path points inside the repository tree; "
            "pass an external credentialed path for real benchmark data"
        )
    return resolved


def _path_for_benchmark(
    paths: Mapping[str, str | Path] | str | Path | None,
    benchmark: str,
) -> str | Path | None:
    if isinstance(paths, Mapping):
        return paths.get(benchmark)
    if paths is None or _benchmark_key(benchmark) == MEDDOCAN:
        return paths
    root = Path(paths)
    if root.is_dir():
        candidate = root / f"{benchmark}.jsonl"
        if candidate.exists():
            return candidate
        candidate = root / benchmark
        if candidate.exists():
            return candidate
    return root


def _load_rows(path: Path) -> list[Mapping[str, Any]]:
    if path.is_dir():
        rows: list[Mapping[str, Any]] = []
        for child in sorted(path.iterdir()):
            if child.is_dir():
                rows.extend(_load_rows(child))
            elif child.suffix.lower() in _ROW_EXTENSIONS | _CONLL_EXTENSIONS:
                rows.extend(_load_rows(child))
            elif child.suffix.lower() == ".ann":
                rows.extend(_rows_from_brat(child))
        return rows

    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return [
            row
            for row in (
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if isinstance(row, Mapping)
        ]
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = (
            raw.get("records")
            or raw.get("documents")
            or raw.get("fixtures")
            or raw.get("examples")
            or raw
            if isinstance(raw, Mapping)
            else raw
        )
        if isinstance(rows, Mapping):
            rows = [rows]
        if not isinstance(rows, list):
            raise ValueError(f"benchmark JSON must contain records: {path}")
        return [row for row in rows if isinstance(row, Mapping)]
    if suffix == ".ann":
        return _rows_from_brat(path)
    if suffix in _CONLL_EXTENSIONS:
        return _rows_from_conll(path)
    raise ValueError(f"unsupported multilingual NER source file: {path}")


def _record_from_row(
    source: MultilingualNerSource,
    row: Mapping[str, Any],
    index: int,
    *,
    split: str,
    source_path: Path,
) -> MultilingualNerRecord:
    text = _record_text(row)
    language = str(row.get("language") or row.get("lang") or source.language)
    record_id = str(
        row.get("id")
        or row.get("record_id")
        or row.get("document_id")
        or f"{source.benchmark}-{index + 1}"
    )
    raw_spans = (
        row.get("spans")
        or row.get("entities")
        or row.get("annotations")
        or row.get("mentions")
        or []
    )
    spans = tuple(
        sorted(
            (
                _span_from_mapping(source, span, text=text)
                for span in raw_spans
                if isinstance(span, Mapping)
            ),
            key=lambda span: (span.start, span.end, span.source_label),
        )
    )
    return MultilingualNerRecord(
        record_id=record_id,
        benchmark=source.benchmark,
        text=text,
        spans=spans,
        split=str(row.get("split") or split),
        language=language,
        metadata={
            **_clean_metadata(row.get("metadata") or {}),
            "source_path_hash": _path_hash(source_path),
            "source_record_id": str(row.get("source_record_id") or record_id),
        },
    )


def _span_from_mapping(
    source: MultilingualNerSource,
    span: Mapping[str, Any],
    *,
    text: str,
) -> MultilingualNerSpan:
    if source.benchmark == CMEEE and _uses_cmeee_offsets(span):
        start, end = _cmeee_span_offsets(span)
        source_label = str(span.get("type") or "")
        declared_text = span.get("entity")
        if not source_label:
            raise ValueError("CMeEE span missing non-empty type")
        if not isinstance(declared_text, str) or not declared_text:
            raise ValueError("CMeEE span missing non-empty entity text")
    else:
        start, end = _span_offsets(span)
        source_label = str(
            span.get("source_label")
            or span.get("label")
            or span.get("entity_type")
            or span.get("type")
            or span.get("category")
            or OTHER
        )
        declared_text = span.get("text")
        if declared_text is None:
            declared_text = span.get("mention")
        if declared_text is not None:
            declared_text = str(declared_text)

    mapping = map_multilingual_ner_label(source.benchmark, source_label)
    if start < 0 or end <= start or end > len(text):
        raise ValueError(
            f"{source.benchmark} span offsets {start}:{end} are outside text length "
            f"{len(text)}"
        )
    span_text = text[start:end]
    if declared_text is not None and span_text != declared_text:
        raise ValueError(
            f"{source.benchmark} span text mismatch at {start}:{end}: "
            f"expected {declared_text!r}, found {span_text!r}"
        )
    return MultilingualNerSpan(
        start=start,
        end=end,
        source_label=mapping.source_label,
        canonical_label=mapping.canonical_label,
        text=span_text,
        mapped=mapping.mapped,
        metadata=_clean_metadata(span.get("metadata") or {}),
    )


def _uses_cmeee_offsets(span: Mapping[str, Any]) -> bool:
    return "start_idx" in span or "end_idx" in span


def _cmeee_span_offsets(span: Mapping[str, Any]) -> tuple[int, int]:
    start = _int_value(span.get("start_idx"))
    inclusive_end = _int_value(span.get("end_idx"))
    if start is None or inclusive_end is None:
        raise ValueError("CMeEE span requires integer start_idx and end_idx")
    return start, inclusive_end + 1


def _span_offsets(span: Mapping[str, Any]) -> tuple[int, int]:
    for start_key, end_key in (
        ("start", "end"),
        ("span_start", "span_end"),
        ("offset_start", "offset_end"),
        ("begin", "end"),
    ):
        start = _int_value(span.get(start_key))
        end = _int_value(span.get(end_key))
        if start is not None and end is not None:
            return start, end

    offsets = span.get("offsets") or span.get("char_offsets")
    if isinstance(offsets, Sequence) and not isinstance(offsets, (str, bytes)):
        first = offsets[0] if offsets else None
        if isinstance(first, Sequence) and len(first) >= 2:
            start = _int_value(first[0])
            end = _int_value(first[1])
            if start is not None and end is not None:
                return start, end
    raise ValueError(f"span missing integer offsets: {span!r}")


def _rows_from_brat(path: Path) -> list[Mapping[str, Any]]:
    text_path = path.with_suffix(".txt")
    if not text_path.exists():
        raise ValueError(f"BRAT annotation is missing paired text file: {text_path}")
    text = text_path.read_text(encoding="utf-8")
    spans: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("T"):
            continue
        pieces = line.split("\t")
        if len(pieces) < 2:
            continue
        header = pieces[1].replace(";", " ").split()
        if len(header) < 3:
            continue
        label = header[0]
        start = int(header[1])
        end = int(header[2])
        spans.append(
            {
                "end": end,
                "label": label,
                "start": start,
                "text": pieces[2] if len(pieces) > 2 else text[start:end],
            }
        )
    return [
        {
            "id": path.stem,
            "metadata": {"loader_kind": "brat"},
            "spans": spans,
            "text": text,
        }
    ]


def _rows_from_conll(path: Path) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    tokens: list[str] = []
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            if tokens:
                rows.append(_row_from_tokens(path, len(rows), tokens, labels))
                tokens = []
                labels = []
            continue
        if stripped.startswith("#"):
            continue
        delimiter = "\t" if "\t" in stripped else None
        parts = next(csv.reader([stripped], delimiter=delimiter or " "))
        parts = [part for part in parts if part]
        if len(parts) < 2:
            continue
        tokens.append(parts[0])
        labels.append(parts[-1])
    if tokens:
        rows.append(_row_from_tokens(path, len(rows), tokens, labels))
    return rows


def _row_from_tokens(
    path: Path,
    index: int,
    tokens: Sequence[str],
    labels: Sequence[str],
) -> Mapping[str, Any]:
    text, offsets = _tokens_to_text(tokens)
    spans: list[dict[str, Any]] = []
    active_label = ""
    active_start: int | None = None
    active_end: int | None = None
    for token, label, (start, end) in zip(tokens, labels, offsets, strict=True):
        prefix, source_label = _bio_parts(label)
        if prefix in {"B", "S"} or source_label != active_label:
            if active_label and active_start is not None and active_end is not None:
                spans.append(
                    {
                        "end": active_end,
                        "label": active_label,
                        "start": active_start,
                        "text": text[active_start:active_end],
                    }
                )
            active_label = source_label if source_label else ""
            active_start = start if active_label else None
            active_end = end if active_label else None
            if prefix == "S" and active_label:
                spans.append(
                    {
                        "end": end,
                        "label": active_label,
                        "start": start,
                        "text": token,
                    }
                )
                active_label = ""
                active_start = None
                active_end = None
            continue
        if source_label and active_label:
            active_end = end
        elif active_label and active_start is not None and active_end is not None:
            spans.append(
                {
                    "end": active_end,
                    "label": active_label,
                    "start": active_start,
                    "text": text[active_start:active_end],
                }
            )
            active_label = ""
            active_start = None
            active_end = None
    if active_label and active_start is not None and active_end is not None:
        spans.append(
            {
                "end": active_end,
                "label": active_label,
                "start": active_start,
                "text": text[active_start:active_end],
            }
        )
    return {
        "id": f"{path.stem}-{index + 1}",
        "metadata": {"loader_kind": "conll"},
        "spans": spans,
        "text": text,
    }


def _tokens_to_text(tokens: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    text = ""
    offsets: list[tuple[int, int]] = []
    for token in tokens:
        if text:
            text += " "
        start = len(text)
        text += token
        offsets.append((start, len(text)))
    return text, offsets


def _bio_parts(label: str) -> tuple[str, str]:
    normalized = str(label or "O").strip()
    if normalized.upper() == "O":
        return "O", ""
    if "-" in normalized and normalized[0].upper() in {"B", "I", "E", "S"}:
        return normalized[0].upper(), normalized[2:]
    return "B", normalized


def _record_text(row: Mapping[str, Any]) -> str:
    if isinstance(row.get("text"), str):
        return str(row["text"])
    tokens = row.get("tokens")
    if isinstance(tokens, Sequence) and not isinstance(tokens, (str, bytes)):
        return " ".join(str(token) for token in tokens)
    parts = [
        str(row[key])
        for key in ("title", "abstract", "note_text", "sentence")
        if isinstance(row.get(key), str)
    ]
    return " ".join(part for part in parts if part).strip()


def _benchmark_key(value: str) -> str:
    return str(value).strip().lower().replace("_", "-")


def _label_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _int_value(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    return None


def _text_hash(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _path_hash(path: Path) -> str:
    return f"sha256:{hashlib.sha256(str(path).encode('utf-8')).hexdigest()}"


def _clean_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): _plain_metadata(item)
        for key, item in value.items()
        if str(key).lower()
        not in {"text", "note", "note_text", "raw_text", "document_text"}
    }


def _plain_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _clean_metadata(value)
    if isinstance(value, (list, tuple)):
        return [_plain_metadata(item) for item in value]
    return value


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_unique_ids(fixtures: Sequence[BenchmarkFixture]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for fixture in fixtures:
        if fixture.fixture_id in seen and fixture.fixture_id not in duplicates:
            duplicates.append(fixture.fixture_id)
        seen.add(fixture.fixture_id)
    if duplicates:
        quoted = ", ".join(repr(item) for item in duplicates)
        raise ValueError(f"duplicate benchmark fixture id(s): {quoted}")


def collect_unmapped_labels(
    results: Iterable[MultilingualNerLoadResult],
) -> dict[str, tuple[str, ...]]:
    """Return unmapped source labels by benchmark."""

    labels: defaultdict[str, set[str]] = defaultdict(set)
    for result in results:
        labels[result.benchmark].update(result.unmapped_labels)
    return {
        benchmark: tuple(sorted(values))
        for benchmark, values in sorted(labels.items())
        if values
    }


__all__ = [
    "CANTEMIST",
    "CHIP_CDN",
    "CMEEE",
    "DEFT",
    "DEFAULT_SPLIT",
    "IMCS_V2_NER",
    "MEDDOCAN",
    "MULTILINGUAL_NER",
    "MULTILINGUAL_NER_BENCHMARKS",
    "MULTILINGUAL_NER_SOURCES",
    "NAAMAPADAM",
    "PHARMACONER",
    "LabelMappingResult",
    "MultilingualNerCorpusRequired",
    "MultilingualNerLoadResult",
    "MultilingualNerRecord",
    "MultilingualNerSource",
    "MultilingualNerSpan",
    "RowAdapter",
    "collect_unmapped_labels",
    "load_multilingual_ner_benchmark",
    "load_multilingual_ner_fixtures",
    "map_multilingual_ner_label",
    "multilingual_ner_suite_metadata",
    "source_for",
]
