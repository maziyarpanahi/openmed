"""Synthetic MMS Simple Tabulation tables. No WHO content or credentials."""

import csv
import socket
import traceback

import pytest

from openmed.clinical.grounding.loaders import read_icd11_mms
from openmed.clinical.grounding.vocab import VocabLoaderError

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
    assert result.languages == ("en-gb", "es", "hi")
    assert result.categories["Z9"].titles == {
        "en-gb": "Parent, synthetic",
        "es": "Raíz, sintética",
        "hi": "नमूना",
    }
    assert result.categories["Q2"].titles == {"en-gb": "Child", "es": "Niño"}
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
