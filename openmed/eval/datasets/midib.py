"""Loader and counts-only scorer for user-downloaded MIDI-B DICOM data.

MIDI-B (the Medical Image De-Identification Benchmark) pairs DICOM files that
carry synthetic identifiers with a SQLite answer key.  Each answer-key row
belongs to one image and lists the checks a de-identified copy must satisfy:
text removed, dates shifted, UIDs changed, burned-in pixels hidden and
research-relevant values retained.

This module reads both from caller-supplied paths, runs a de-identifier over
the images one at a time and counts the outcomes.  It downloads nothing, keeps
no de-identified copy and reports no element value, UID, path or pixel data.

A file the de-identifier rejects is never credited.  Its checks are counted as
``file_failed``, because an absent file trivially contains no identifier and
would otherwise look like a perfect removal.

``pydicom`` and ``numpy`` belong to the ``multimodal`` extra and are imported
when a dataset is loaded or scored.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import re
import sqlite3
import tempfile
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openmed.eval.datasets.licenses import license_for
from openmed.multimodal.exceptions import MissingDependencyError

MIDI_B = "midi-b"

TEXT_REMOVED = "text_removed"
DATE_SHIFTED = "date_shifted"
UID_CHANGED = "uid_changed"
PIXELS_HIDDEN = "pixels_hidden"
VALUE_RETAINED = "value_retained"
MAPPING_CONSISTENT = "mapping_consistent"

#: Answer-key action -> report category.
MIDI_B_ACTION_TO_CATEGORY: Mapping[str, str] = {
    "text_removed": TEXT_REMOVED,
    "date_shifted": DATE_SHIFTED,
    "uid_changed": UID_CHANGED,
    "pixels_hidden": PIXELS_HIDDEN,
    "tag_retained": VALUE_RETAINED,
    "text_retained": VALUE_RETAINED,
    "text_notnull": VALUE_RETAINED,
    "pixels_retained": VALUE_RETAINED,
    "uid_consistent": MAPPING_CONSISTENT,
    "patid_consistent": MAPPING_CONSISTENT,
}
MIDI_B_CHECK_CATEGORIES: tuple[str, ...] = (
    TEXT_REMOVED,
    DATE_SHIFTED,
    UID_CHANGED,
    PIXELS_HIDDEN,
    VALUE_RETAINED,
    MAPPING_CONSISTENT,
)

DEIDENTIFIER_ERROR = "deidentifier_error"
UNREADABLE_OUTPUT = "unreadable_output"
MISSING_SOURCE = "missing_source"
#: Reasons a file can fail before any of its checks is evaluated.
MIDI_B_FILE_FAILURE_REASONS: tuple[str, ...] = (
    DEIDENTIFIER_ERROR,
    UNREADABLE_OUTPUT,
    MISSING_SOURCE,
)

#: Reads a source DICOM path and writes the de-identified copy to the second.
MidiBDeidentifier = Callable[[Path, Path], Any]

_INSTALL_HINT = 'Install with: pip install "openmed[multimodal]".'
_STUDY, _SERIES, _INSTANCE, _ANSWERS, _SCOPE = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "AnswerData",
    "scope",
)
_REQUIRED_COLUMNS = (_STUDY, _SERIES, _INSTANCE, _ANSWERS)
_SCOPE_COLUMNS = {
    "instance": _INSTANCE,
    "series": _SERIES,
    "study": _STUDY,
    "patient": _STUDY,
}

# One step of an answer-key tag path: a standard tag, or a private tag written
# as group, quoted creator and element offset. Steps are joined by item indexes.
_TAG_STEP = (
    r'<\((?P<group>[0-9a-f]{4}),(?:"(?P<creator>[^"]*)",(?P<offset>[0-9a-f]{2})'
    r"|(?P<element>[0-9a-f]{4}))\)>"
)
_TAG_STEP_RE = re.compile(_TAG_STEP, re.IGNORECASE)
_ITEM_RE = re.compile(r"\[<(\d+)>\]")
_WORD_RE = re.compile(r"\w+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d*)?|\.\d+")

# Words too common to prove that a removed or retained phrase is present.
_STOPWORDS = frozenset(
    "a an and are as at be by for from in is it no not of on or that the this to "
    "was were with".split()
)


@dataclass(frozen=True)
class MidiBAnswerRow:
    """One answer-key row. Identifying fields are kept out of ``repr``."""

    scope: str
    uid: str = field(repr=False)
    answers: str = field(repr=False)


@dataclass(frozen=True)
class MidiBImage:
    """One source image and the UIDs the answer key addresses it by."""

    path: Path = field(repr=False)
    study_uid: str = field(repr=False)
    series_uid: str = field(repr=False)
    instance_uid: str = field(repr=False)


@dataclass(frozen=True)
class MidiBDataset:
    """A user-supplied MIDI-B directory joined with its answer key."""

    images: tuple[MidiBImage, ...]
    rows: tuple[MidiBAnswerRow, ...]


@dataclass(frozen=True)
class MidiBCheckCounts:
    """Outcome counts for one check category.

    Attributes:
        passed: Checks the de-identified file satisfied.
        failed: Checks the de-identified file did not satisfy.
        file_failed: Checks that were never evaluated because their file could
            not be de-identified. They count against ``pass_rate``.
        unscored: Checks that could not be decided, for example a pixel check on
            data no installed decoder reads. They are left out of ``pass_rate``.
    """

    passed: int = 0
    failed: int = 0
    file_failed: int = 0
    unscored: int = 0

    @property
    def pass_rate(self) -> float | None:
        """Return the share of decided checks that passed, or ``None``."""

        decided = self.passed + self.failed + self.file_failed
        return self.passed / decided if decided else None

    def to_dict(self) -> dict[str, int | float | None]:
        """Return the counts as a JSON-serializable mapping."""

        return {
            "passed": self.passed,
            "failed": self.failed,
            "file_failed": self.file_failed,
            "unscored": self.unscored,
            "pass_rate": self.pass_rate,
        }


@dataclass(frozen=True)
class MidiBReport:
    """Counts-only MIDI-B result.

    Attributes:
        files_scored: Files that were de-identified and checked.
        files_failed: Failed file count for every known reason.
            ``missing_source`` counts answer-key targets without an image.
        categories: Check counts keyed by category.
    """

    files_scored: int
    files_failed: Mapping[str, int]
    categories: Mapping[str, MidiBCheckCounts]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report without any dataset content."""

        return {
            "suite": MIDI_B,
            "license": license_for(MIDI_B).to_dict(),
            "files": {
                "scored": self.files_scored,
                "failed": sum(self.files_failed.values()),
                "failed_by_reason": dict(self.files_failed),
            },
            "categories": {
                name: counts.to_dict() for name, counts in self.categories.items()
            },
        }


@dataclass(frozen=True)
class _Check:
    action: str
    tag_path: str
    value: str
    action_text: str


def load_midib(
    path: str | Path, *, answer_key: str | Path | None = None
) -> MidiBDataset:
    """Load a user-downloaded MIDI-B directory and its answer key.

    The warnings of ``pydicom`` quote element values, so they are not shown.

    Args:
        path: Directory that holds the DICOM files, searched recursively.
        answer_key: SQLite answer key. When omitted, the directory must contain
            exactly one ``*.db`` file.

    Returns:
        The images and answer-key rows. No pixel data is read yet.

    Raises:
        MissingDependencyError: If ``pydicom`` is not installed.
        ValueError: If the directory holds no DICOM file, two files share an
            instance UID, or the answer key is absent, ambiguous or malformed.
    """

    root = Path(path)
    if not root.is_dir():
        raise ValueError("MIDI-B path must be an existing directory")
    if answer_key is None:
        candidates = sorted(root.rglob("*.db"))
        if len(candidates) != 1:
            raise ValueError(
                "MIDI-B directory must contain exactly one *.db answer key; "
                f"found {len(candidates)}. Pass answer_key=... instead."
            )
        answer_key = candidates[0]
    rows = _read_answer_key(Path(answer_key))
    with _quiet_pydicom():
        images = tuple(_iter_images(root))
    if not images:
        raise ValueError("MIDI-B directory contains no readable DICOM file")
    if len({image.instance_uid for image in images}) != len(images):
        raise ValueError("MIDI-B directory contains duplicate SOP instance UIDs")
    return MidiBDataset(images=images, rows=rows)


def score_midib(
    dataset: MidiBDataset, deidentify: MidiBDeidentifier | None = None
) -> MidiBReport:
    """De-identify every MIDI-B image and count answer-key outcomes.

    Each de-identified copy lives in a temporary directory only while its checks
    run. Any exception from ``deidentify`` marks that file as failed; the
    exception itself is discarded because it may quote dataset content. So are
    Python warnings and the ``pydicom`` log for the length of the run.

    Args:
        dataset: Result of :func:`load_midib`.
        deidentify: Callable that reads its first path and writes the
            de-identified copy to its second. The default runs
            :func:`openmed.multimodal.deidentify_dicom_headers`, which does not
            redact burned-in text.

    Returns:
        A counts-only report.
    """

    run = _default_deidentifier if deidentify is None else deidentify
    rows_by_target: dict[tuple[str, str], list[MidiBAnswerRow]] = defaultdict(list)
    for row in dataset.rows:
        rows_by_target[(row.scope, row.uid)].append(row)

    tally: Counter[tuple[str, str]] = Counter()
    failures: Counter[str] = Counter()
    # Replacement values are only comparable once every file has been seen, so
    # consistency checks are resolved after the loop.
    replacements: dict[tuple[str, str], set[str]] = defaultdict(set)
    consistency: Counter[tuple[str, str, str | None]] = Counter()
    matched: set[tuple[str, str]] = set()
    files_scored = 0

    for image in dataset.images:
        targets = (
            (_INSTANCE, image.instance_uid),
            (_SERIES, image.series_uid),
            (_STUDY, image.study_uid),
        )
        rows = [row for target in targets for row in rows_by_target.get(target, ())]
        if not rows:
            continue
        matched.update(targets)
        checks = [check for row in rows for check in _parse_checks(row.answers)]
        with (
            _quiet_pydicom(),
            tempfile.TemporaryDirectory(prefix="openmed-midib-") as workspace,
        ):
            redacted, failure = _deidentified_copy(image, run, Path(workspace))
            if failure is not None:
                failures[failure] += 1
                for check in checks:
                    tally[_category(check), "file_failed"] += 1
                continue
            files_scored += 1
            _record_replacements(replacements, image, redacted)
            for check in checks:
                if check.action in {"uid_consistent", "patid_consistent"}:
                    consistency[_consistency_key(check, redacted)] += 1
                    continue
                tally[_category(check), _evaluate(check, redacted)] += 1

    for (kind, original, replacement), count in consistency.items():
        outcome = _consistency_outcome(replacements, kind, original, replacement)
        tally[MAPPING_CONSISTENT, outcome] += count

    for target, rows in rows_by_target.items():
        if target in matched:
            continue
        failures[MISSING_SOURCE] += 1
        for row in rows:
            for check in _parse_checks(row.answers):
                tally[_category(check), "file_failed"] += 1

    return MidiBReport(
        files_scored=files_scored,
        files_failed={
            reason: failures[reason] for reason in MIDI_B_FILE_FAILURE_REASONS
        },
        categories={
            category: MidiBCheckCounts(
                passed=tally[category, "passed"],
                failed=tally[category, "failed"],
                file_failed=tally[category, "file_failed"],
                unscored=tally[category, "unscored"],
            )
            for category in MIDI_B_CHECK_CATEGORIES
        },
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _read_answer_key(path: Path) -> tuple[MidiBAnswerRow, ...]:
    if not path.is_file():
        raise ValueError("MIDI-B answer key must be an existing file")
    try:
        with closing(
            sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        ) as connection:
            cursor = connection.execute("SELECT * FROM answer_data")
            columns = [name.casefold() for name, *_ in cursor.description]
            records = cursor.fetchall()
    except sqlite3.Error:
        raise ValueError(
            "MIDI-B answer key is not a readable SQLite file with an answer_data table"
        ) from None
    missing = [name for name in _REQUIRED_COLUMNS if name.casefold() not in columns]
    if missing:
        raise ValueError(
            "MIDI-B answer key lacks answer_data columns: " + ", ".join(missing)
        )
    if not records:
        raise ValueError("MIDI-B answer key contains no rows")
    return tuple(_answer_row(dict(zip(columns, record))) for record in records)


def _answer_row(record: Mapping[str, Any]) -> MidiBAnswerRow:
    scope = _INSTANCE
    if _SCOPE in record:
        try:
            scope = _SCOPE_COLUMNS[_unwrap(record[_SCOPE]).casefold()]
        except KeyError:
            raise ValueError("MIDI-B answer key uses an unknown scope") from None
    uid = _unwrap(record[scope.casefold()])
    if not uid:
        raise ValueError("MIDI-B answer key has a row without its scope UID")
    return MidiBAnswerRow(
        scope=scope, uid=uid, answers=str(record[_ANSWERS.casefold()] or "")
    )


def _iter_images(root: Path) -> Iterator[MidiBImage]:
    pydicom = _import_optional("pydicom")
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            header = pydicom.dcmread(
                path,
                stop_before_pixels=True,
                specific_tags=[_STUDY, _SERIES, _INSTANCE],
            )
            image = MidiBImage(
                path=path,
                study_uid=str(header.StudyInstanceUID),
                series_uid=str(header.SeriesInstanceUID),
                instance_uid=str(header.SOPInstanceUID),
            )
        except Exception:  # Not a DICOM image: answer key, mapping or license file.
            continue
        yield image


def _parse_checks(answers: str) -> list[_Check]:
    try:
        payload = json.loads(answers)
        entries = list(payload.values())
        checks = [
            _Check(
                action=_unwrap(entry["action"]),
                tag_path=str(entry.get("tag_ds") or ""),
                value=_unwrap(entry.get("value")),
                action_text=_unwrap(entry.get("action_text")),
            )
            for entry in entries
        ]
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("MIDI-B answer key has malformed AnswerData") from None
    if any(check.action not in MIDI_B_ACTION_TO_CATEGORY for check in checks):
        raise ValueError("MIDI-B answer key uses an unknown action")
    return checks


def _unwrap(value: Any) -> str:
    """Return an answer-key field without its enclosing angle brackets."""

    text = "" if value is None else str(value).strip()
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1].strip()
    return text


def _category(check: _Check) -> str:
    return MIDI_B_ACTION_TO_CATEGORY[check.action]


# ---------------------------------------------------------------------------
# De-identification
# ---------------------------------------------------------------------------


def _default_deidentifier(source: Path, output: Path) -> None:
    from openmed.multimodal import DicomHeaderDeidPolicy, deidentify_dicom_headers

    deidentify_dicom_headers(source, policy=DicomHeaderDeidPolicy(output_path=output))


def _deidentified_copy(
    image: MidiBImage, run: MidiBDeidentifier, workspace: Path
) -> tuple[Any, str | None]:
    pydicom = _import_optional("pydicom")
    output = workspace / "deidentified.dcm"
    try:
        run(image.path, output)
    except MissingDependencyError:
        raise
    except Exception:
        return None, DEIDENTIFIER_ERROR
    try:
        redacted = pydicom.dcmread(output)
        # Parse every element now so a corrupt one fails the file, not a check.
        for _ in redacted.iterall():
            pass
    except Exception:
        return None, UNREADABLE_OUTPUT
    return redacted, None


def _record_replacements(
    replacements: dict[tuple[str, str], set[str]], image: MidiBImage, redacted: Any
) -> None:
    pydicom = _import_optional("pydicom")
    source = pydicom.dcmread(
        image.path, stop_before_pixels=True, specific_tags=["PatientID"]
    )
    for kind, original, keyword in (
        ("uid_consistent", image.study_uid, _STUDY),
        ("uid_consistent", image.series_uid, _SERIES),
        ("uid_consistent", image.instance_uid, _INSTANCE),
        ("patid_consistent", _text(source.get("PatientID")), "PatientID"),
    ):
        replacements[kind, original].add(_text(redacted.get(keyword)))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _evaluate(check: _Check, redacted: Any) -> str:
    if check.action == "pixels_hidden":
        return _pixels_hidden(check, redacted)
    if check.action == "pixels_retained":
        pixel_data = redacted.get("PixelData")
        digest = hashlib.md5(pixel_data or b"", usedforsecurity=False).hexdigest()
        return _outcome(bool(pixel_data) and digest == check.action_text.casefold())

    element = _find_element(redacted, check.tag_path)
    if check.action == "tag_retained":
        return _outcome(element is not None)
    found = "" if element is None else _text(element.value)
    if check.action == "text_notnull":
        return _outcome(bool(found))

    if check.action in {"text_removed", "text_retained"}:
        expected = check.action_text or check.value
        if not expected:
            return "unscored"
        if check.action == "text_retained":
            return _outcome(_text_present(expected, found, every_word=True))
        return _outcome(not _text_present(expected, found, every_word=False))

    # date_shifted and uid_changed: the original value must be gone.
    if not check.value:
        return "unscored"
    return _outcome(_joined(check.value) not in _joined(found))


def _text_present(expected: str, found: str, *, every_word: bool) -> bool:
    """Return whether ``found`` still carries ``expected``.

    A removed value leaks as soon as one of its words survives, while a retained
    value needs all of them. Common words are ignored in both directions.
    """

    expected, found = expected.casefold(), found.casefold()
    if not found:
        return False
    if _NUMBER_RE.fullmatch(expected) and _NUMBER_RE.fullmatch(found):
        return float(expected) == float(found)
    if expected in found:
        return True
    words = set(_WORD_RE.findall(expected)) - _STOPWORDS
    if not words:
        return False
    # A single character matches almost any text, so it must be a whole word.
    found_words = set(_WORD_RE.findall(found))
    survives = [
        word in found if len(word) > 1 else word in found_words for word in words
    ]
    return all(survives) if every_word else any(survives)


def _pixels_hidden(check: _Check, redacted: Any) -> str:
    """Check that the annotated box carries no content in any frame."""

    np = _import_optional("numpy")
    try:
        box = json.loads(check.action_text)
        x0, y0 = (int(value) for value in box["top_left"])
        x1, y1 = (int(value) for value in box["bottom_right"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("MIDI-B answer key has a malformed pixel region") from None
    if "PixelData" not in redacted:
        return "passed"
    try:
        pixels = np.asarray(redacted.pixel_array)
    except Exception:  # No installed decoder reads this transfer syntax.
        return "unscored"
    samples = int(redacted.get("SamplesPerPixel") or 1)
    pixels = pixels.reshape(-1, int(redacted.Rows), int(redacted.Columns), samples)
    region = pixels[:, max(y0, 0) : y1, max(x0, 0) : x1, :]
    if not region.size:
        return "failed"
    lowest, highest = region.min(axis=(1, 2)), region.max(axis=(1, 2))
    return _outcome(bool(np.array_equal(lowest, highest)))


def _consistency_key(check: _Check, redacted: Any) -> tuple[str, str, str | None]:
    element = _find_element(redacted, check.tag_path)
    return check.action, check.value, None if element is None else _text(element.value)


def _consistency_outcome(
    replacements: Mapping[tuple[str, str], set[str]],
    kind: str,
    original: str,
    replacement: str | None,
) -> str:
    if replacement is None:  # The element was removed, so nothing can disagree.
        return "passed"
    known = replacements.get((kind, original))
    if known is None:  # A reference to an object outside the scored files.
        return "unscored"
    return _outcome(known == {replacement})


def _outcome(satisfied: bool) -> str:
    return "passed" if satisfied else "failed"


def _find_element(dataset: Any, tag_path: str) -> Any | None:
    """Resolve an answer-key tag path, or return ``None`` when it is absent."""

    element: Any | None = None
    position = 0
    while True:
        step = _TAG_STEP_RE.match(tag_path, position)
        if step is None:
            raise ValueError("MIDI-B answer key has a malformed tag path")
        if dataset is not None:
            element = _find_child(dataset, step)
        position = step.end()
        if position == len(tag_path):
            return element
        item = _ITEM_RE.match(tag_path, position)
        if item is None:
            raise ValueError("MIDI-B answer key has a malformed tag path")
        position = item.end()
        dataset = _sequence_item(element, int(item[1]))
        element = None


def _find_child(dataset: Any, step: re.Match[str]) -> Any | None:
    group = int(step["group"], 16)
    if step["creator"] is None:
        tag = (group, int(step["element"], 16))
        return dataset[tag] if tag in dataset else None
    offset = int(step["offset"], 16)
    creator = step["creator"].strip().casefold()
    for element in dataset:
        if (
            element.tag.group == group
            and element.tag.element & 0xFF == offset
            and str(element.private_creator or "").strip().casefold() == creator
        ):
            return element
    return None


def _sequence_item(element: Any | None, index: int) -> Any | None:
    if element is None or element.VR != "SQ" or index >= len(element.value):
        return None
    return element.value[index]


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _joined(value: str) -> str:
    return value.replace("\\", "")


@contextmanager
def _quiet_pydicom() -> Iterator[None]:
    """Drop warnings, which quote the value or UID that ``pydicom`` objects to."""

    logger = logging.getLogger("pydicom")
    level = logger.level
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logger.setLevel(logging.CRITICAL + 1)  # Child loggers follow it.
        try:
            yield
        finally:
            logger.setLevel(level)


def _import_optional(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise MissingDependencyError(
            dependency=name, instruction=_INSTALL_HINT
        ) from exc


__all__ = [
    "DATE_SHIFTED",
    "DEIDENTIFIER_ERROR",
    "MAPPING_CONSISTENT",
    "MIDI_B",
    "MIDI_B_ACTION_TO_CATEGORY",
    "MIDI_B_CHECK_CATEGORIES",
    "MIDI_B_FILE_FAILURE_REASONS",
    "MISSING_SOURCE",
    "MidiBAnswerRow",
    "MidiBCheckCounts",
    "MidiBDataset",
    "MidiBDeidentifier",
    "MidiBImage",
    "MidiBReport",
    "PIXELS_HIDDEN",
    "TEXT_REMOVED",
    "UID_CHANGED",
    "UNREADABLE_OUTPUT",
    "VALUE_RETAINED",
    "load_midib",
    "score_midib",
]
