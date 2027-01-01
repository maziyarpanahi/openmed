"""Offline tests for ``scripts/docs/check_regulatory_claims.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "docs" / "check_regulatory_claims.py"


def _load_lint() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_regulatory_claims", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lint = _load_lint()


def _lint_page(root: Path, text: str) -> int:
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "page.md").write_text(text, encoding="utf-8")
    return lint.main(["--root", str(root)])


def test_fda_clearance_claim_fails_with_file_and_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = "# Page\n\nOpenMed is FDA-cleared for diagnosis.\n"

    assert _lint_page(tmp_path, text) == 1
    assert "docs/page.md:3: FDA-cleared:" in capsys.readouterr().out


def test_negated_disclaimers_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = "This software is not a medical device.\nIt is not FDA-cleared.\n"

    assert _lint_page(tmp_path, text) == 0
    assert "OK" in capsys.readouterr().out


def test_ce_marked_claim_survives_a_nearby_negation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = "Not a medical device, but the kit is CE marked.\n"

    assert _lint_page(tmp_path, text) == 1
    assert "docs/page.md:1: CE-marked:" in capsys.readouterr().out


def test_negation_does_not_cover_a_separate_claim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = "It is not a medical device and is FDA-cleared.\n"

    assert _lint_page(tmp_path, text) == 1
    assert "docs/page.md:1: FDA-cleared:" in capsys.readouterr().out


def test_current_repository_docs_pass(capsys: pytest.CaptureFixture[str]) -> None:
    assert lint.main(["--root", str(ROOT)]) == 0
    assert "OK" in capsys.readouterr().out


@pytest.mark.parametrize(
    "text",
    [
        "OpenMed has not been clinically validated.\n",
        "OpenMed is not FDA-cleared, CE-marked, or clinically validated.\n",
        "OpenMed is neither FDA-cleared nor CE-marked.\n",
        "No OpenMed release is FDA approved or certified for clinical use.\n",
        "It is **not** FDA-cleared.\n",
        "OpenMed is not, and does not claim to be, CE marked.\n",
        "Maple is a general model, not a released clinical SLM or\n"
        "clinically validated summarizer.\n",
        "Quote phrases such as `FDA-cleared` only when rejecting them.\n",
        "```text\nOpenMed is FDA-cleared\n```\n",
    ],
)
def test_common_disclaimer_forms_pass(tmp_path: Path, text: str) -> None:
    assert _lint_page(tmp_path, text) == 0


@pytest.mark.parametrize(
    ("text", "location"),
    [
        ("OpenMed was clinically-validated at three sites.\n", "page.md:1:"),
        ("OpenMed is not slow.\nIt is FDA approved.\n", "page.md:2:"),
        ("It is not FDA-cleared; it is clinically validated.\n", "page.md:1:"),
        ("OpenMed is fast, however it is CE-marked.\n", "page.md:1:"),
        ("- Not a medical device\n- FDA-cleared for triage\n", "page.md:2:"),
        ("Wrapped prose that\nis certified for clinical use.\n", "page.md:2:"),
    ],
)
def test_claims_fail_with_the_line_of_the_phrase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, location: str
) -> None:
    assert _lint_page(tmp_path, text) == 1
    assert f"docs/{location}" in capsys.readouterr().out


def test_allowlisted_line_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = "OpenMed is FDA-cleared in this quoted counterexample."
    monkeypatch.setattr(lint, "ALLOWED_LINES", (("docs/page.md", line),))

    assert _lint_page(tmp_path, f"{line}\n") == 0
