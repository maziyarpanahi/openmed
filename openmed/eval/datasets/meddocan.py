"""Local BRAT loader for the Spanish MEDDOCAN de-identification benchmark."""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from secrets import token_bytes

from openmed.eval.annotation.brat_io import parse_brat
from openmed.eval.annotation.toolkit import AnnotationValidationError
from openmed.eval.datasets.multilingual_ner import (
    DEFAULT_SPLIT,
    MEDDOCAN,
    MultilingualNerCorpusRequired,
    MultilingualNerLoadResult,
    MultilingualNerRecord,
    MultilingualNerSpan,
    _path_hash,
    _resolve_local_source,
    map_multilingual_ner_label,
)

_LABEL_TOKEN = re.compile(r"[^\W\d][\w-]*")
_SPLIT_FOLDERS = {
    "train": ("train", "training"),
    "dev": ("dev", "development", "validation"),
    "test": ("test",),
}
_SPLIT_NAMES = {name for aliases in _SPLIT_FOLDERS.values() for name in aliases}


def load_meddocan(
    path: str | Path | None = None,
    *,
    split: str = DEFAULT_SPLIT,
    allow_repo_path: bool = False,
) -> MultilingualNerLoadResult:
    """Load UTF-8 BRAT pairs from an explicitly supplied MEDDOCAN directory.

    BRAT annotations must be continuous text-bound records.

    Args:
        path: Local release root or a directory of BRAT pairs for one split.
        split: Requested partition (train, dev/development/validation, or test).
        allow_repo_path: Test-only opt-in for repository synthetic fixtures.

    Returns:
        Spanish de-identification records and the set of unmapped source labels.

    Raises:
        MultilingualNerCorpusRequired: If a usable local directory is missing.
        ValueError: If the split, BRAT files, or their annotations are invalid.
    """
    requested = next(
        (key for key, names in _SPLIT_FOLDERS.items() if split in names), None
    )
    if requested is None:
        raise ValueError("MEDDOCAN split must be train, dev, or test")

    if isinstance(path, str) and not path.strip():
        path = None
    try:
        root = _resolve_local_source(MEDDOCAN, path, allow_repo_path=allow_repo_path)
    except (MultilingualNerCorpusRequired, OSError, RuntimeError, ValueError):
        raise MultilingualNerCorpusRequired(
            "MEDDOCAN requires an explicit local corpus directory outside the "
            "repository tree (unless loading repository synthetic fixtures)"
        ) from None
    if not root.is_dir():
        raise MultilingualNerCorpusRequired(
            "MEDDOCAN requires an explicit local corpus directory"
        )

    records: list[MultilingualNerRecord] = []
    try:
        split_root = _split_directory(root, requested)
        pairs = _paired_files(split_root)
        hash_secret = token_bytes(32)
        for text_path, ann_path in pairs:
            digest = hashlib.sha256(text_path.stem.encode("utf-8")).hexdigest()
            record_id = f"{MEDDOCAN}-{requested}-{digest}"
            text = text_path.read_bytes().decode("utf-8")
            annotations = ann_path.read_bytes().decode("utf-8")
            records.append(
                MultilingualNerRecord(
                    record_id=record_id,
                    benchmark=MEDDOCAN,
                    text=text,
                    spans=_parse_spans(text, annotations, record_id, hash_secret),
                    language="es",
                    split=split,
                    metadata={
                        "loader_kind": "brat",
                        "source_path_hash": _path_hash(text_path),
                    },
                )
            )
    except (OSError, UnicodeError):
        raise ValueError("MEDDOCAN BRAT files must be readable UTF-8") from None

    unmapped = {
        span.source_label for row in records for span in row.spans if not span.mapped
    }
    return MultilingualNerLoadResult(
        benchmark=MEDDOCAN,
        records=tuple(records),
        split=split,
        source_path=str(root),
        unmapped_labels=tuple(sorted(unmapped)),
    )


def _split_directory(root: Path, requested: str) -> Path:
    wrapped = root / MEDDOCAN
    if wrapped.is_symlink():
        raise ValueError("MEDDOCAN corpus must not contain symbolic links")
    if wrapped.is_dir():
        root = wrapped

    names = _SPLIT_FOLDERS[requested]
    if root.name == "brat" and root.parent.name in _SPLIT_NAMES:
        if root.parent.name not in names:
            raise ValueError("MEDDOCAN source directory belongs to another split")
        return root
    if root.name in _SPLIT_NAMES and root.name not in names:
        raise ValueError("MEDDOCAN source directory belongs to another split")

    split_dirs = [
        child
        for child in root.iterdir()
        if child.name in _SPLIT_NAMES and (child.is_symlink() or child.is_dir())
    ]
    if split_dirs:
        matches = [child for child in split_dirs if child.name in names]
        if len(matches) != 1:
            raise ValueError("MEDDOCAN requires exactly one requested split directory")
        root = matches[0]
        if root.is_symlink():
            raise ValueError("MEDDOCAN corpus must not contain symbolic links")

    brat = root / "brat"
    if brat.is_symlink():
        raise ValueError("MEDDOCAN corpus must not contain symbolic links")
    return brat if brat.is_dir() else root


def _paired_files(root: Path) -> list[tuple[Path, Path]]:
    def raise_walk_error(error: OSError) -> None:
        raise error

    texts: dict[str, Path] = {}
    annotations: dict[str, Path] = {}
    for folder, dirs, files in os.walk(root, onerror=raise_walk_error):
        dirs.sort()
        if _SPLIT_NAMES.intersection(dirs):
            raise ValueError("MEDDOCAN source must contain only the requested split")
        parent = Path(folder)
        if any((parent / name).is_symlink() for name in dirs):
            raise ValueError("MEDDOCAN corpus must not contain symbolic links")
        for path in (parent / name for name in sorted(files)):
            if path.suffix not in {".txt", ".ann"}:
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(
                    "MEDDOCAN requires regular BRAT files without symbolic links"
                )
            target = texts if path.suffix == ".txt" else annotations
            if path.stem in target:
                raise ValueError("MEDDOCAN contains duplicate document IDs")
            target[path.stem] = path

    if not texts and not annotations:
        raise ValueError("MEDDOCAN source contains no BRAT file pairs")
    if texts.keys() != annotations.keys() or any(
        path.with_suffix(".ann") != annotations[stem] for stem, path in texts.items()
    ):
        raise ValueError(
            "MEDDOCAN requires paired .txt and .ann files in the same folder"
        )
    return [(texts[stem], annotations[stem]) for stem in sorted(texts)]


def _parse_spans(
    text: str, annotations: str, record_id: str, hash_secret: bytes
) -> tuple[MultilingualNerSpan, ...]:
    # Validate each native label together so duplicate native spans still fail,
    # even when different native labels share a canonical label at one offset.
    groups: defaultdict[str, list[str]] = defaultdict(list)
    mapping_by_label = {}
    annotation_ids: set[str] = set()
    for line in annotations.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t", 2)
        if len(fields) != 3 or not (descriptor := fields[1].split(maxsplit=1)):
            raise ValueError("MEDDOCAN contains a malformed BRAT annotation")
        annotation_id = fields[0].strip()
        if annotation_id in annotation_ids:
            raise ValueError("MEDDOCAN contains a duplicate BRAT annotation ID")
        annotation_ids.add(annotation_id)

        label = descriptor[0]
        if _LABEL_TOKEN.fullmatch(unicodedata.normalize("NFC", label)) is None:
            raise ValueError("MEDDOCAN contains an invalid BRAT label token")
        mapping = mapping_by_label.get(label)
        if mapping is None:
            mapping = map_multilingual_ner_label(MEDDOCAN, label)
            mapping_by_label[label] = mapping
        offsets = descriptor[1] if len(descriptor) == 2 else ""
        groups[label].append(
            f"{annotation_id}\t{mapping.canonical_label} {offsets}\t{fields[2]}"
        )

    records: list[MultilingualNerSpan] = []
    for label, lines in groups.items():
        mapping = mapping_by_label[label]
        try:
            spans = parse_brat(
                text, "\n".join(lines), doc_id=record_id, hash_secret=hash_secret
            )
        except AnnotationValidationError:
            raise ValueError(
                "MEDDOCAN invalid BRAT annotation; check record syntax, offsets, "
                "annotated text, and duplicate spans"
            ) from None
        records.extend(
            MultilingualNerSpan(
                start=span.start,
                end=span.end,
                source_label=label,
                canonical_label=mapping.canonical_label,
                text=text[span.start : span.end],
                mapped=mapping.mapped,
                metadata={"annotation_format": "brat"},
            )
            for span in spans
        )
    return tuple(
        sorted(records, key=lambda span: (span.start, span.end, span.source_label))
    )


__all__ = ["load_meddocan"]
