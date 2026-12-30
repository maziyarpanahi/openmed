"""Source-of-truth guards for the WAV metadata reference page.

The page's refusal table must list exactly the ``WavMetadataError`` categories
the parser raises, every ``WavMetadata`` field must have a table row, and each
Python snippet on the page must run as written against synthetic bytes.
"""

from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path

from openmed.multimodal.wav_metadata import WavMetadata

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "openmed" / "multimodal" / "wav_metadata.py"
PAGE = ROOT / "docs" / "multimodal" / "wav-metadata.md"

RAISED_CATEGORY_RE = re.compile(r'WavMetadataError\("([a-z][a-z0-9_]*)"\)')
CATEGORY_ROW_RE = re.compile(r"^\|\s*`(wav_[a-z0-9_]+)`\s*\|", re.MULTILINE)
PYTHON_FENCE_RE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)

CHANGE_NOTE_PHRASES = (
    "This contribution",
    "this contribution",
    "change note",
    "This PR",
)


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_page_lists_exactly_the_categories_the_module_raises() -> None:
    raised = set(RAISED_CATEGORY_RE.findall(MODULE.read_text(encoding="utf-8")))
    documented = set(CATEGORY_ROW_RE.findall(_page()))

    assert raised
    assert documented == raised


def test_page_documents_every_metadata_field_in_its_table() -> None:
    page = _page()

    for field in fields(WavMetadata):
        assert re.search(
            rf"^\|\s*`{re.escape(field.name)}`\s*\|", page, re.MULTILINE
        ), field.name


def test_page_does_not_describe_itself_as_a_change_note() -> None:
    page = _page()

    for phrase in CHANGE_NOTE_PHRASES:
        assert phrase not in page, phrase


def test_python_snippets_run_as_written() -> None:
    snippets = PYTHON_FENCE_RE.findall(_page())

    assert snippets
    for index, snippet in enumerate(snippets):
        exec(compile(snippet, f"wav-metadata.md snippet {index}", "exec"), {})
