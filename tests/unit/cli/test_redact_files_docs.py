"""Drift tests ensuring redact-files docs cover every report field and error code."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = REPO_ROOT / "openmed" / "cli" / "redact_files.py"
GUIDE_PATH = REPO_ROOT / "docs" / "guides" / "file-redaction.md"


def _collect_error_codes(tree: ast.AST) -> set[str]:
    codes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "code":
            if isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, str
            ):
                codes.add(node.value.value)
    return codes


def _collect_to_dict_keys(tree: ast.AST) -> set[str]:
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in {
            "RedactionOffset",
            "FileRedactionSummary",
        }:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "to_dict":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Dict):
                            for key in sub.keys:
                                if isinstance(key, ast.Constant) and isinstance(
                                    key.value, str
                                ):
                                    keys.add(key.value)
                        elif isinstance(sub, ast.Subscript) and isinstance(
                            sub.ctx, ast.Store
                        ):
                            sl = sub.slice
                            if isinstance(sl, ast.Constant) and isinstance(
                                sl.value, str
                            ):
                                keys.add(sl.value)
    return keys


def test_file_redaction_guide_documents_all_error_codes() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    codes = _collect_error_codes(tree)
    assert codes, "Expected error codes in openmed/cli/redact_files.py"
    missing = sorted(code for code in codes if f"`{code}`" not in guide)
    assert not missing, f"Undocumented redact-files error codes in guide: {missing}"


def test_file_redaction_guide_documents_all_report_fields() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    fields = _collect_to_dict_keys(tree)
    assert fields, "Expected to_dict fields in openmed/cli/redact_files.py"
    missing = sorted(field for field in fields if f"`{field}`" not in guide)
    assert not missing, f"Undocumented redact-files report fields in guide: {missing}"
