"""Tests for the user-supplied MIDI-B loader and scorer.

Every image and answer key here is synthetic and built inside the test.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import warnings
from pathlib import Path
from typing import Any

import pytest

pydicom = pytest.importorskip("pydicom")
np = pytest.importorskip("numpy")

from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

from openmed.eval.datasets import MIDI_B, license_for, load_midib, score_midib
from openmed.eval.datasets.midib import MIDI_B_CHECK_CATEGORIES

ROOT_UID = "1.2.826.0.1.3680043.10.543.77"
STUDY_UID = f"{ROOT_UID}.1"
SERIES_UID = f"{ROOT_UID}.2"
PATIENT_NAME = "SYNTHETIC^RIVERA"
PATIENT_ID = "SYN-48213"
STUDY_DATE = "20200101"
COMMENT = "Contrast given. Call Dr Quillfeather"
BOX = {"top_left": [1, 1], "bottom_right": [5, 3], "text": "RIVERA"}


def _instance_uid(index: int) -> str:
    return f"{ROOT_UID}.3.{index}"


def _write_image(path: Path, index: int) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = _instance_uid(index)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = _instance_uid(index)
    dataset.StudyInstanceUID = STUDY_UID
    dataset.SeriesInstanceUID = SERIES_UID
    dataset.Modality = "CT"
    dataset.PatientName = PATIENT_NAME
    dataset.PatientID = PATIENT_ID
    dataset.StudyDate = STUDY_DATE
    dataset.SliceThickness = "2.5"
    dataset.ImageComments = COMMENT
    reference = Dataset()
    reference.ReferencedSOPClassUID = CTImageStorage
    reference.ReferencedSOPInstanceUID = _instance_uid(1)
    dataset.ReferencedImageSequence = Sequence([reference])
    block = dataset.private_block(0x0013, "SYNTH CREATOR", create=True)
    block.add_new(0x10, "LO", "phantom-7")
    pixels = np.full((8, 8), 20, dtype=np.uint8)
    pixels[1:3, 1:5:2] = 255
    dataset.Rows = dataset.Columns = 8
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.PixelData = pixels.tobytes()
    dataset.save_as(path, enforce_file_format=True)


def _check(
    action: str, tag: str = "<(7fe0,0010)>", value: str = "", text: str | None = None
) -> dict[str, Any]:
    return {
        "tag_ds": tag,
        "tag_name": "<unused>",
        "value": f"<{value}>",
        "action": f"<{action}>",
        "action_text": None if text is None else f"<{text}>",
    }


NAME_REMOVED = _check("text_removed", "<(0010,0010)>", PATIENT_NAME, PATIENT_NAME)
DATE_SHIFTED = _check("date_shifted", "<(0008,0020)>", STUDY_DATE)
STUDY_CHANGED = _check("uid_changed", "<(0020,000d)>", STUDY_UID)
STUDY_CONSISTENT = _check("uid_consistent", "<(0020,000d)>", STUDY_UID)
BOX_HIDDEN = _check("pixels_hidden", text=json.dumps(BOX))
THICKNESS_RETAINED = _check("text_retained", "<(0018,0050)>", "2.5", "2.50")
STANDARD_CHECKS = (
    NAME_REMOVED,
    DATE_SHIFTED,
    STUDY_CHANGED,
    STUDY_CONSISTENT,
    BOX_HIDDEN,
    THICKNESS_RETAINED,
)


def _write_key(path: Path, rows: list[dict[str, str]]) -> Path:
    columns = list(rows[0])
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE answer_data ({', '.join(columns)})")
        connection.executemany(
            f"INSERT INTO answer_data VALUES ({', '.join('?' * len(columns))})",
            [tuple(row.values()) for row in rows],
        )
    connection.close()
    return path


def _row(index: int, checks: tuple[dict[str, Any], ...], **extra: str) -> dict:
    return {
        "StudyInstanceUID": STUDY_UID,
        "SeriesInstanceUID": SERIES_UID,
        "SOPInstanceUID": _instance_uid(index),
        "AnswerData": json.dumps({str(i): check for i, check in enumerate(checks)}),
        **extra,
    }


@pytest.fixture
def images(tmp_path: Path) -> Path:
    root = tmp_path / "midib"
    for index in (1, 2, 3):
        folder = root / f"series-{index}"
        folder.mkdir(parents=True)
        _write_image(folder / "image.dcm", index)
    return root


def _score_one(images: Path, *checks: dict[str, Any], deidentify: Any = shutil.copy):
    """Score one check list against image 1 and return the category counts."""

    key = _write_key(images.parent / "answers.db", [_row(1, checks)])
    report = score_midib(load_midib(images, answer_key=key), deidentify)
    return report.categories


def _edit(change: Any) -> Any:
    def deidentify(source: Path, output: Path) -> None:
        dataset = pydicom.dcmread(source)
        change(dataset)
        dataset.save_as(output)

    return deidentify


def _blank_box(dataset: Any) -> None:
    pixels = dataset.pixel_array.copy()
    pixels[1:3, 1:5] = 0
    dataset.PixelData = pixels.tobytes()


def test_three_file_fixture_reports_per_category_counts(images: Path) -> None:
    _write_key(images / "key.db", [_row(i, STANDARD_CHECKS) for i in (1, 2, 3)])

    report = score_midib(load_midib(images))

    assert report.files_scored == 3
    assert set(report.files_failed.values()) == {0}
    assert tuple(report.categories) == MIDI_B_CHECK_CATEGORIES
    outcomes = {
        name: (counts.passed, counts.failed)
        for name, counts in report.categories.items()
    }
    # Header de-identification alone cannot hide burned-in text.
    assert outcomes == {
        "text_removed": (3, 0),
        "date_shifted": (3, 0),
        "uid_changed": (3, 0),
        "pixels_hidden": (0, 3),
        "value_retained": (3, 0),
        "mapping_consistent": (3, 0),
    }
    assert report.categories["pixels_hidden"].pass_rate == 0.0


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        ("raises", "deidentifier_error"),
        ("writes garbage", "unreadable_output"),
        ("writes nothing", "unreadable_output"),
    ],
)
def test_rejected_file_is_failed_and_never_counts_as_removed(
    images: Path, outcome: str, reason: str
) -> None:
    key = _write_key(images / "key.db", [_row(i, STANDARD_CHECKS) for i in (1, 2, 3)])
    remove_identifiers = _edit(lambda dataset: dataset.clear())

    def deidentify(source: Path, output: Path) -> None:
        if source.parent.name == "series-2":
            if outcome == "raises":
                raise RuntimeError(f"cannot process {PATIENT_NAME}")
            if outcome == "writes garbage":
                output.write_bytes(b"not a dicom file")
            return
        remove_identifiers(source, output)

    report = score_midib(load_midib(images, answer_key=key), deidentify)

    assert report.files_scored == 2
    assert report.files_failed[reason] == 1
    assert sum(report.files_failed.values()) == 1
    removed = report.categories["text_removed"]
    assert (removed.passed, removed.failed, removed.file_failed) == (2, 0, 1)
    assert removed.pass_rate == pytest.approx(2 / 3)
    assert PATIENT_NAME not in json.dumps(report.to_dict())


def test_answer_rows_without_an_image_are_failures(images: Path) -> None:
    key = _write_key(
        images / "key.db", [_row(1, (NAME_REMOVED,)), _row(9, (NAME_REMOVED,))]
    )

    report = score_midib(load_midib(images, answer_key=key))

    assert report.files_failed["missing_source"] == 1
    assert report.categories["text_removed"].file_failed == 1
    assert report.categories["text_removed"].passed == 1


def test_report_and_reprs_hold_no_dataset_values(images: Path) -> None:
    key = _write_key(images / "key.db", [_row(i, STANDARD_CHECKS) for i in (1, 2, 3)])
    dataset = load_midib(images, answer_key=key)

    payload = score_midib(dataset).to_dict()

    rendered = json.dumps(payload) + repr(dataset)
    for value in (PATIENT_NAME, PATIENT_ID, STUDY_DATE, ROOT_UID, str(images)):
        assert value not in rendered
    assert payload["suite"] == MIDI_B
    assert payload["license"] == license_for(MIDI_B).to_dict()
    assert payload["files"]["failed"] == 0


def test_run_prints_and_logs_no_dataset_values(
    images: Path, capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """``pydicom`` warns about an invalid value by quoting it."""

    invalid_uid = f"{ROOT_UID}.QUILLFEATHER"
    path = images / "series-1" / "image.dcm"
    with pydicom.config.disable_value_validation():
        source = pydicom.dcmread(path)
        source.StudyInstanceUID = invalid_uid
        source.save_as(path)
    key = _write_key(images / "key.db", [_row(1, (NAME_REMOVED,))])
    with pytest.warns(UserWarning, match="QUILLFEATHER"):
        str(pydicom.dcmread(path).StudyInstanceUID)
    caplog.clear()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = score_midib(load_midib(images, answer_key=key), shutil.copy)

    assert report.files_scored == 1
    assert not caught
    assert not caplog.records
    assert capfd.readouterr() == ("", "")
    # The caller's own pydicom work warns again afterwards.
    assert logging.getLogger("pydicom.pixels").isEnabledFor(logging.WARNING)


def test_series_and_study_rows_apply_to_every_image_in_scope(images: Path) -> None:
    key = _write_key(
        images / "key.db",
        [
            _row(1, (NAME_REMOVED,), scope="<Patient>"),
            _row(1, (DATE_SHIFTED,), scope="<Series>"),
            _row(1, (THICKNESS_RETAINED,), scope="<Instance>"),
        ],
    )

    report = score_midib(load_midib(images, answer_key=key))

    assert report.categories["text_removed"].passed == 3
    assert report.categories["date_shifted"].passed == 3
    assert report.categories["value_retained"].passed == 1


def test_copy_without_deidentification_fails_every_removal(images: Path) -> None:
    counts = _score_one(images, *STANDARD_CHECKS)

    for name in ("text_removed", "date_shifted", "uid_changed", "pixels_hidden"):
        assert (counts[name].passed, counts[name].failed) == (0, 1), name
    assert counts["value_retained"].passed == 1


def test_one_surviving_word_is_a_leak_but_common_words_are_not(images: Path) -> None:
    removed = _check("text_removed", "<(0020,4000)>", COMMENT, "Call Dr Quillfeather")

    def leave(text: str) -> Any:
        return _edit(lambda dataset: setattr(dataset, "ImageComments", text))

    leaked = _score_one(images, removed, deidentify=leave("per QUILLFEATHER"))
    assert leaked["text_removed"].failed == 1
    (images.parent / "answers.db").unlink()
    phrase = _check("text_removed", "<(0020,4000)>", COMMENT, "the clinic of Oake")
    clean = _score_one(images, phrase, deidentify=leave("the scan of a phantom"))
    assert clean["text_removed"].passed == 1


def test_retained_values_need_every_word_and_an_unchanged_image(images: Path) -> None:
    source = pydicom.dcmread(images / "series-1" / "image.dcm")
    digest = hashlib.md5(source.PixelData, usedforsecurity=False).hexdigest()
    checks = (
        _check("text_retained", "<(0020,4000)>", COMMENT, "Contrast given"),
        _check("tag_retained", "<(0010,0010)>"),
        _check("text_notnull", "<(0008,0060)>"),
        _check("pixels_retained", text=digest),
    )

    assert _score_one(images, *checks)["value_retained"].passed == 4

    def damage(dataset: Any) -> None:
        dataset.ImageComments = "Contrast"
        dataset.Modality = ""
        del dataset.PatientName
        _blank_box(dataset)

    (images.parent / "answers.db").unlink()
    damaged = _score_one(images, *checks, deidentify=_edit(damage))
    assert damaged["value_retained"].failed == 4


def test_private_and_nested_tag_paths_are_resolved(images: Path) -> None:
    nested = "<(0008,1140)>[<0000>]<(0008,1155)>"
    counts = _score_one(
        images,
        _check("text_retained", '<(0013,"SYNTH CREATOR",10)>', text="phantom-7"),
        _check("uid_changed", nested, _instance_uid(1)),
        _check("uid_changed", nested.replace("0000", "0004"), _instance_uid(1)),
    )

    assert counts["value_retained"].passed == 1
    assert (counts["uid_changed"].passed, counts["uid_changed"].failed) == (1, 1)


def test_blanked_box_passes_and_partly_blanked_box_fails(images: Path) -> None:
    hidden = _score_one(images, BOX_HIDDEN, deidentify=_edit(_blank_box))
    assert hidden["pixels_hidden"].passed == 1

    def blank_one_row(dataset: Any) -> None:
        pixels = dataset.pixel_array.copy()
        pixels[1, 1:5] = 0
        dataset.PixelData = pixels.tobytes()

    (images.parent / "answers.db").unlink()
    partial = _score_one(images, BOX_HIDDEN, deidentify=_edit(blank_one_row))
    assert partial["pixels_hidden"].failed == 1


def test_undecidable_checks_are_unscored(images: Path) -> None:
    def break_pixels(dataset: Any) -> None:
        dataset.PixelData = b"\0\0"

    counts = _score_one(
        images,
        BOX_HIDDEN,
        _check("text_removed", "<(0010,0010)>"),
        _check("uid_consistent", "<(0020,000d)>", f"{ROOT_UID}.404"),
        deidentify=_edit(break_pixels),
    )

    for name in ("pixels_hidden", "text_removed", "mapping_consistent"):
        assert counts[name].unscored == 1, name
        assert counts[name].pass_rate is None


def test_uid_replaced_differently_across_files_is_inconsistent(images: Path) -> None:
    key = _write_key(
        images / "key.db", [_row(i, (STUDY_CONSISTENT,)) for i in (1, 2, 3)]
    )
    issued = iter(range(100, 200))

    def new_study(dataset: Any) -> None:
        dataset.StudyInstanceUID = f"{ROOT_UID}.{next(issued)}"

    report = score_midib(load_midib(images, answer_key=key), _edit(new_study))

    assert report.categories["mapping_consistent"].failed == 3


def test_loader_reports_unusable_input_without_values(
    images: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        load_midib(images)
    with pytest.raises(ValueError, match="existing directory"):
        load_midib(tmp_path / "absent")
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database" * 100)
    with pytest.raises(ValueError, match="readable SQLite"):
        load_midib(images, answer_key=broken)
    partial = _write_key(tmp_path / "partial.db", [{"SOPInstanceUID": "1"}])
    with pytest.raises(ValueError, match="lacks answer_data columns"):
        load_midib(images, answer_key=partial)
    shutil.copy(images / "series-1/image.dcm", images / "series-2/copy.dcm")
    key = _write_key(tmp_path / "key.db", [_row(1, (NAME_REMOVED,))])
    with pytest.raises(ValueError, match="duplicate") as duplicate:
        load_midib(images, answer_key=key)
    assert ROOT_UID not in str(duplicate.value)


@pytest.mark.parametrize(
    ("check", "message"),
    [
        (_check("text_moved", "<(0010,0010)>", "x"), "unknown action"),
        (_check("tag_retained", "PatientName"), "malformed tag path"),
        (_check("pixels_hidden", text="[1, 2]"), "malformed pixel region"),
    ],
)
def test_malformed_answers_stop_the_run(
    images: Path, check: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _score_one(images, check)
