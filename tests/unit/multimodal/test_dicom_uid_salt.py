"""DICOM replacement UIDs are keyed by a project secret, never a shipped constant."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest

from openmed.multimodal import (
    DicomDeidentificationError,
    DicomHeaderDeidPolicy,
    deidentify_dicom_headers,
    redact_document,
)

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

import openmed.multimodal.dicom as dicom_module

ENV_VAR = "OPENMED_DICOM_UID_SALT"
STUDY_UID = "1.2.826.0.1.3680043.10.543.11"
SERIES_UID = "1.2.826.0.1.3680043.10.543.12"
SOP_UID = "1.2.826.0.1.3680043.10.543.13"
# Obviously synthetic project secrets; never reuse them outside tests.
PROJECT_SALT = "synthetic-project-salt-7f3a91c2"
OTHER_SALT = "synthetic-other-salt-44d00b1e"


@pytest.fixture(autouse=True)
def _no_ambient_salt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)


def _write_source(path: Path) -> Path:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = SOP_UID
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = SOP_UID
    dataset.StudyInstanceUID = STUDY_UID
    dataset.SeriesInstanceUID = SERIES_UID
    dataset.FailedSOPInstanceUIDList = [SOP_UID, SERIES_UID]
    dataset.PatientName = "SYNTHETIC^PATIENT"
    dataset.PatientID = "SYN-0001"
    dataset.save_as(path, enforce_file_format=True)
    return path


def _run(tmp_path: Path, name: str, **policy: Any) -> tuple[Any, Any]:
    source = _write_source(tmp_path / f"{name}-source.dcm")
    output = tmp_path / f"{name}-deid.dcm"
    result = deidentify_dicom_headers(
        source, policy=DicomHeaderDeidPolicy(output_path=output, **policy)
    )
    return result, pydicom.dcmread(output)


def _uids(dataset: Any) -> tuple[str, str, str]:
    return (
        str(dataset.StudyInstanceUID),
        str(dataset.SeriesInstanceUID),
        str(dataset.SOPInstanceUID),
    )


def _legacy_replacement(salt: bytes, uid: str) -> str:
    digest = hashlib.sha256(salt + uid.encode("utf-8")).digest()
    return f"2.25.{uuid.UUID(bytes=digest[:16]).int}"


def _module_constants() -> set[bytes]:
    tree = ast.parse(Path(dicom_module.__file__).read_text(encoding="utf-8"))
    constants: set[bytes] = {b""}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            constants.add(node.value.encode("utf-8"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            constants.add(node.value)
    return constants


def test_module_ships_no_uid_salt_constant() -> None:
    source = Path(dicom_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "openmed-dicom-uid-v1" not in source
    assert "_DEFAULT_UID_SALT" not in source
    assert DicomHeaderDeidPolicy().uid_salt is None
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "uid_salt":
            assert not isinstance(node.value, ast.Constant), ast.unparse(node)
        if isinstance(node, ast.Call) and ast.unparse(node.func) in {
            "policy.get",
            "getattr",
        }:
            arguments = [ast.unparse(item) for item in node.args]
            if "'uid_salt'" in arguments:
                assert arguments[-1] in {"'uid_salt'", "None"}


def test_default_policy_replacements_match_no_shipped_constant(
    tmp_path: Path,
) -> None:
    result, dataset = _run(tmp_path, "default")

    study = str(dataset.StudyInstanceUID)
    assert study.startswith("2.25.")
    assert result.uid_consistency == "run"
    for constant in _module_constants():
        assert study != _legacy_replacement(constant, STUDY_UID)


def test_runs_with_the_same_supplied_salt_link(tmp_path: Path) -> None:
    first, first_ds = _run(tmp_path, "first", uid_salt=PROJECT_SALT)
    second, second_ds = _run(tmp_path, "second", uid_salt=PROJECT_SALT.encode())
    source = _write_source(tmp_path / "mapping-source.dcm")
    mapped = deidentify_dicom_headers(
        source,
        policy={"output_path": tmp_path / "mapping.dcm", "uid_salt": PROJECT_SALT},
    )
    third_ds = pydicom.dcmread(tmp_path / "mapping.dcm")

    assert _uids(first_ds) == _uids(second_ds) == _uids(third_ds)
    assert first.uid_consistency == second.uid_consistency == "project"
    assert mapped.uid_consistency == "project"
    assert first.uid_salt_fingerprint == second.uid_salt_fingerprint
    assert first.uid_salt_fingerprint == mapped.uid_salt_fingerprint
    assert _uids(first_ds) != _uids(_run(tmp_path, "other", uid_salt=OTHER_SALT)[1])


def test_runs_without_a_salt_do_not_link_but_stay_consistent_inside(
    tmp_path: Path,
) -> None:
    first, first_ds = _run(tmp_path, "first")
    second, second_ds = _run(tmp_path, "second")

    for left, right in zip(_uids(first_ds), _uids(second_ds), strict=True):
        assert left != right
    assert first.uid_consistency == second.uid_consistency == "run"
    assert first.uid_salt_fingerprint != second.uid_salt_fingerprint
    for dataset in (first_ds, second_ds):
        assert dataset.file_meta.MediaStorageSOPInstanceUID == dataset.SOPInstanceUID
        assert list(dataset.FailedSOPInstanceUIDList) == [
            dataset.SOPInstanceUID,
            dataset.SeriesInstanceUID,
        ]


def test_environment_salt_applies_when_the_policy_sets_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, supplied = _run(tmp_path, "supplied", uid_salt=PROJECT_SALT)
    monkeypatch.setenv(ENV_VAR, PROJECT_SALT)

    first, first_ds = _run(tmp_path, "first")
    _, second_ds = _run(tmp_path, "second")
    _, overridden = _run(tmp_path, "override", uid_salt=OTHER_SALT)

    assert _uids(first_ds) == _uids(second_ds) == _uids(supplied)
    assert first.uid_consistency == "project"
    assert _uids(overridden) != _uids(first_ds)


def test_empty_environment_salt_counts_as_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, "")

    result, _ = _run(tmp_path, "empty")

    assert result.uid_consistency == "run"


@pytest.mark.parametrize(
    "salt",
    ["", b"", "x" * 15, b"x" * 15, "é" * 7],
    ids=["empty-text", "empty-bytes", "short-text", "short-bytes", "short-utf8"],
)
def test_short_salts_are_refused_before_writing(tmp_path: Path, salt: Any) -> None:
    source = _write_source(tmp_path / "source.dcm")
    output = tmp_path / "deid.dcm"

    with pytest.raises(DicomDeidentificationError) as caught:
        deidentify_dicom_headers(
            source, policy=DicomHeaderDeidPolicy(output_path=output, uid_salt=salt)
        )

    assert caught.value.reason_code == "uid_salt_too_short"
    assert str(caught.value) == "uid_salt_too_short"
    assert not output.exists()


def test_short_environment_salt_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_VAR, "too-short")

    with pytest.raises(DicomDeidentificationError, match="uid_salt_too_short"):
        _run(tmp_path, "short-env")


@pytest.mark.parametrize(
    "salt", [bytearray(b"s" * 16), "\u00e9" * 8], ids=["bytearray", "utf8-bytes"]
)
def test_sixteen_bytes_is_the_minimum(tmp_path: Path, salt: Any) -> None:
    result, _ = _run(tmp_path, "minimum", uid_salt=salt)

    assert result.uid_consistency == "project"


@pytest.mark.parametrize(
    "salt", [12345678901234567890, ["synthetic"] * 4], ids=["integer", "list"]
)
def test_non_text_salts_are_refused(tmp_path: Path, salt: Any) -> None:
    with pytest.raises(DicomDeidentificationError) as caught:
        _run(tmp_path, "invalid", uid_salt=salt)

    assert caught.value.reason_code == "uid_salt_invalid"


def test_report_holds_a_fingerprint_and_never_the_salt(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, "report", uid_salt=PROJECT_SALT)

    report = result.to_audit_report()
    serialized = json.dumps(report, sort_keys=True)
    salt = PROJECT_SALT.encode()

    assert report["uid_consistency"] == "project"
    assert re.fullmatch(r"hmac-sha256:[0-9a-f]{64}", report["uid_salt_fingerprint"])
    for leaked in (
        PROJECT_SALT,
        salt.hex(),
        base64.b64encode(salt).decode(),
        hashlib.sha256(salt).hexdigest(),
    ):
        assert leaked not in serialized


def test_document_handler_reports_and_honours_the_salt(tmp_path: Path) -> None:
    reports = []
    datasets = []
    for name in ("first", "second"):
        source = _write_source(tmp_path / f"{name}-source.dcm")
        output = tmp_path / f"{name}.dcm"
        document = redact_document(
            source,
            policy=DicomHeaderDeidPolicy(output_path=output, uid_salt=PROJECT_SALT),
        )
        reports.append(document.metadata["dicom_header_deid"])
        datasets.append(pydicom.dcmread(output))

    assert _uids(datasets[0]) == _uids(datasets[1])
    assert [report["uid_consistency"] for report in reports] == ["project"] * 2
    assert reports[0]["uid_salt_fingerprint"] == reports[1]["uid_salt_fingerprint"]
    assert PROJECT_SALT not in json.dumps(reports)
