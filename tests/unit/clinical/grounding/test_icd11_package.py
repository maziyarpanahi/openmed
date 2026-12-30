"""Synthetic MMS Simple Tabulation tables. No WHO content or credentials."""

import csv
import hashlib
import json
import socket
import traceback
from importlib.util import find_spec

import pytest

from openmed.clinical.grounding.loaders import (
    build_icd11_package,
    load_icd11_package,
    read_icd11_mms,
)
from openmed.clinical.grounding.systems import system_uri
from openmed.clinical.grounding.vocab import VocabLoaderError
from openmed.interop.icd11_api import ICD11_MMS_SYSTEM

RELEASE = "2026-01"
ROOT = "http://id.who.int/icd/release/11/2026-01/mms/"
HEADER = ["Linearization URI", "Code", "Title", "ClassKind", "DepthInKind"]


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="," if path.suffix == ".csv" else "\t")
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def test_multilingual_offline(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket, "socket", deny)
    en = table(
        tmp_path / "en.txt",
        [
            (ROOT + "1", "Z9", "Parent, synthetic", "category", 1),
            (ROOT + "2", "Q2", "- Child", "category", 2),
        ],
    )
    es = table(
        tmp_path / "es.csv",
        [
            (ROOT + "1", "Z9", "Raíz, sintética", "category", 1),
            (ROOT + "2", "Q2", "- Niño", "category", 2),
        ],
    )
    hi = table(tmp_path / "hi.tsv", [(ROOT + "1", "Z9", "नमूना", "category", 1)])
    files = {"hi": hi, "es": es, "en-GB": en}
    result = read_icd11_mms(files, release=RELEASE)
    assert result == read_icd11_mms(dict(reversed(files.items())), release=RELEASE)
    assert result.release == RELEASE
    assert result.languages == ("en-GB", "es", "hi")
    assert result.categories["Z9"].titles == {
        "en-GB": "Parent, synthetic",
        "es": "Raíz, sintética",
        "hi": "नमूना",
    }
    assert result.categories["Q2"].titles == {"en-GB": "Child", "es": "Niño"}
    assert "Niño" not in repr(result.categories["Q2"])
    assert set(tmp_path.iterdir()) == set(files.values())


def test_hierarchy_uses_category_depth_not_code_prefix(tmp_path):
    path = table(
        tmp_path / "input.tsv",
        [
            (ROOT + "0", "", "Chapter", "chapter", 1),
            (ROOT + "1", "", "- Group", "block", 1),
            (ROOT + "2", "A", "- - Root", "category", 1),
            (ROOT + "3", "B", "- - - Child", "category", 2),
            (ROOT + "4", "C", "- - - - Grandchild", "category", 3),
            (ROOT + "5", "D", "- - - Sibling", "category", 2),
            (ROOT + "6", "A.1", "- - Other root", "category", 1),
        ],
    )
    categories = read_icd11_mms({"en": path}, release=RELEASE).categories
    assert {key: item.parent_code for key, item in categories.items()} == {
        "A": None,
        "B": "A",
        "C": "B",
        "D": "A",
        "A.1": None,
    }
    assert categories["C"].titles["en"] == "Grandchild"


ROW = (ROOT + "1", "A", "PRIVATE_TITLE", "category", 1)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [ROW, ROW],
        [(ROOT + "1", "PRIVATE/PATH", "Title", "category", 1)],
        [(ROOT + "1", "A", "Title\x00", "category", 1)],
        [ROW[:-1]],
        [(*ROW[:-1], 0)],
        [(*ROW[:-1], "bad")],
        [(ROOT + "1", "", "PRIVATE_TITLE", "category", 1)],
        [(ROOT + "1", "A", "", "category", 1)],
        [(ROOT + "1", "A", "PRIVATE_TITLE", "unknown", 1)],
        [(ROOT.replace(RELEASE, "2025-01") + "1", *ROW[1:])],
        [ROW, (ROOT + "2", "B", "Child", "category", 3)],
        *[
            [
                ROW,
                (ROOT + "2", "", "Grouping", kind, 1),
                (ROOT + "3", "B", "Child", "category", 2),
            ]
            for kind in ("block", "chapter")
        ],
    ],
)
def test_reject_bad_table(tmp_path, rows):
    path = table(tmp_path / "PRIVATE_PATH", rows)
    with pytest.raises(VocabLoaderError) as error:
        read_icd11_mms({"en": path}, release=RELEASE)
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize("data", [None, b"\xff", b"wrong\theader", b'"unclosed'])
def test_input_errors_redacted(tmp_path, data):
    path = tmp_path / "PRIVATE_PATH"
    if data is not None:
        path.write_bytes(data)
    with pytest.raises(VocabLoaderError) as error:
        read_icd11_mms({"en": path}, release=RELEASE)
    assert "PRIVATE_PATH" not in "".join(traceback.format_exception(error.value))


def test_conflicting_translations(tmp_path):
    en = table(tmp_path / "en.tsv", [ROW, (ROOT + "2", "B", "Child", "category", 2)])
    fr = table(tmp_path / "fr.tsv", [(ROOT + "2", "B", "Racine", "category", 1)])
    with pytest.raises(VocabLoaderError, match="hierarchy"):
        read_icd11_mms({"en": en, "fr": fr}, release=RELEASE)
    with pytest.raises(VocabLoaderError, match="language"):
        read_icd11_mms({"en": en, "EN": en}, release=RELEASE)
    with pytest.raises(VocabLoaderError, match="release"):
        read_icd11_mms({"en": en}, release="2026-13")


@pytest.fixture
def inputs(tmp_path):
    return {
        "es": table(
            tmp_path / "private-es.csv",
            [
                (ROOT + "1", "A", "Raíz", "category", 1),
                (ROOT + "2", "X", "- Hijo", "category", 2),
                (ROOT + "3", "Q", "- - Nieto", "category", 3),
                (ROOT + "4", "X.1", "- Otro", "category", 2),
            ],
        ),
        "hi": table(
            tmp_path / "private-hi.tsv",
            [
                (ROOT + "1", "A", "नमूना", "category", 1),
            ],
        ),
    }


def check_operations(index):
    assert system_uri("icd-11-mms") == ICD11_MMS_SYSTEM
    assert index.lookup("A", system=ICD11_MMS_SYSTEM, display_language="HI") == "नमूना"
    assert index.lookup("A", display_language="es") == "Raíz"
    assert index.lookup("X") == "Hijo"
    assert index.lookup("X", display_language="hi") is None
    assert index.lookup("missing") is None
    assert index.lookup("A", system="icd10cm") is None
    assert index.validate_code("Q", system="icd11")
    assert index.validate_code("A", display="नमूना")
    assert index.validate_code("A", display="नमूना", display_language="hi")
    assert not index.validate_code("A", display="नमूना", display_language="es")
    assert not index.validate_code("X", system="loinc")
    assert not index.validate_code("unknown")
    assert index.subsumes("A", "Q", system=ICD11_MMS_SYSTEM)
    assert index.subsumes("Q", "Q")
    assert not index.subsumes("Q", "A")
    assert not index.subsumes("X", "X.1")
    assert not index.subsumes("unknown", "unknown")
    assert not index.subsumes("A", "Q", system="icd10cm")


def test_local_operations(inputs):
    check_operations(read_icd11_mms(inputs, release=RELEASE))


@pytest.fixture
def package(tmp_path, inputs, monkeypatch):
    # The draft must still exercise the standalone reader before #6326 merges.
    if find_spec("openmed.clinical.terminology.package") is None:
        pytest.skip("Requires the shared manifest from #6326")
    monkeypatch.setattr(
        socket, "socket", lambda *a, **kw: pytest.fail("network access")
    )
    directory = tmp_path / "private-package"
    manifest = build_icd11_package(
        inputs, directory, release=RELEASE, effective_date="2026-01-01"
    )
    return directory, manifest


def test_package_round_trip(package, inputs, tmp_path):
    from jsonschema import Draft202012Validator

    from openmed.clinical.terminology.package import VocabularyPackageManifest
    from openmed.core.schemas.contract_registry import default_schema_contract_registry

    directory, manifest = package
    raw = (directory / "manifest.json").read_bytes()
    payload = json.loads(raw)
    schema = (
        default_schema_contract_registry().contract("vocabulary_package").load_schema()
    )
    Draft202012Validator(schema).validate(payload)
    assert VocabularyPackageManifest.from_dict(payload) == manifest
    assert manifest.system_uri == ICD11_MMS_SYSTEM
    assert manifest.languages == ("es", "hi")
    assert manifest.release_version == RELEASE
    assert manifest.license_class == "user_licensed"
    assert manifest.redistributable is False
    assert manifest.source_artifact_digests == {
        tag: hashlib.sha256(path.read_bytes()).hexdigest()
        for tag, path in inputs.items()
    }
    assert b"private" not in raw and b"Hijo" not in raw
    assert {p.name for p in directory.iterdir()} == {"manifest.json", "concepts.json"}
    other = tmp_path / "second"
    build_icd11_package(
        dict(reversed(inputs.items())),
        other,
        release=RELEASE,
        effective_date="2026-01-01",
    )
    assert (other / "manifest.json").read_bytes() == raw
    for path in inputs.values():
        path.unlink()
    index = load_icd11_package(
        directory,
        system=ICD11_MMS_SYSTEM,
        expected_manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )
    assert index.release == RELEASE
    check_operations(index)


def test_unspecified_languages_do_not_assume_english(package):
    directory, manifest = package
    data = manifest.to_dict()
    del data["languages"]
    (directory / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    index = load_icd11_package(directory)
    assert index.languages == ("es", "hi")
    assert index.lookup("A", display_language="en") is None


@pytest.mark.parametrize(
    "change",
    [
        {"system_uri": "http://loinc.org"},
        {"release_version": "2025-01"},
        {"redistributable": True},
        {"languages": ["es"]},
        {"unknown": "PRIVATE_PAYLOAD"},
    ],
)
def test_reject_inconsistent_manifest(package, change):
    directory, manifest = package
    (directory / "manifest.json").write_text(
        json.dumps(manifest.to_dict() | change), encoding="utf-8"
    )
    with pytest.raises(VocabLoaderError, match="Invalid local MMS package"):
        load_icd11_package(directory)


def test_package_integrity_and_no_overwrite(package, inputs):
    directory, _ = package
    with pytest.raises(VocabLoaderError):
        build_icd11_package(
            inputs, directory, release=RELEASE, effective_date="2026-01-01"
        )
    with pytest.raises(VocabLoaderError):
        load_icd11_package(directory, system="icd10cm")
    with pytest.raises(VocabLoaderError):
        load_icd11_package(directory, expected_manifest_sha256="0" * 64)
    concepts = directory / "concepts.json"
    concepts.write_bytes(concepts.read_bytes().replace(b"Hijo", b"Edited"))
    with pytest.raises(VocabLoaderError):
        load_icd11_package(directory)
    concepts.unlink()
    with pytest.raises(VocabLoaderError):
        load_icd11_package(directory)


@pytest.mark.parametrize("parent", ["missing", "A", "Q"])
def test_reject_invalid_parent_even_with_matching_digest(package, parent):
    directory, manifest = package
    path = directory / "concepts.json"
    data = json.loads(path.read_bytes())
    data["categories"][0][1] = parent
    path.write_text(json.dumps(data), encoding="utf-8")
    payload = manifest.to_dict()
    payload["content_files"]["concepts"]["sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(VocabLoaderError):
        load_icd11_package(directory)
