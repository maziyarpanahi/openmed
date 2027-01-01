"""Keep the file redaction guide in step with ``openmed redact-files``."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from openmed.cli import redact_files
from openmed.cli._output import EXIT_ERROR, EXIT_USAGE

REPO_ROOT = Path(__file__).resolve().parents[3]
GUIDE = REPO_ROOT / "docs" / "guides" / "file-redaction.md"
EXIT_STATUS = {"EXIT_ERROR": EXIT_ERROR, "EXIT_USAGE": EXIT_USAGE}


def _section(heading: str) -> str:
    """Return the guide text from ``heading`` up to the next ``##`` heading."""
    text = GUIDE.read_text(encoding="utf-8")
    assert f"\n## {heading}\n" in text, f"guide has no {heading!r} section"
    body = text.split(f"\n## {heading}\n", 1)[1]
    return re.split(r"^## ", body, maxsplit=1, flags=re.MULTILINE)[0]


def _table_rows(text: str) -> dict[str, list[str]]:
    """Map the code-formatted first cell of each table row to its other cells."""
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        match = re.match(r"\| `([^`]+)`[^|]*\|(.*)\|$", line)
        if match:
            rows[match[1]] = [cell.strip() for cell in match[2].split("|")]
    return rows


def _error_codes() -> dict[str, int]:
    """Collect every ``CliError`` code and exit status from the module source."""
    source = Path(redact_files.__file__).read_text(encoding="utf-8")
    codes: dict[str, int] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        code = keywords.get("code")
        if isinstance(code, ast.Constant):
            exit_code = keywords["exit_code"]
            assert isinstance(exit_code, ast.Name)
            codes[code.value] = EXIT_STATUS[exit_code.id]
    return codes


def _sample_summary() -> dict[str, object]:
    offset = redact_files.RedactionOffset(
        document=0, start=7, end=22, label="NAME", replacement_length=6, line=1
    )
    return redact_files.FileRedactionSummary(
        input_format="lines",
        documents=1,
        redacted_documents=1,
        total_spans=1,
        per_label_counts={"NAME": 1},
        offsets=[offset],
    ).to_dict()


def test_every_report_field_is_documented() -> None:
    summary = _sample_summary()
    offsets_intro = "Each entry in `offsets`"
    summary_text, offset_text = _section("Report fields").split(offsets_intro, 1)

    missing_summary = set(summary) - set(_table_rows(summary_text))
    missing_offset = set(summary["offsets"][0]) - set(_table_rows(offset_text))

    assert not missing_summary, f"undocumented report fields: {missing_summary}"
    assert not missing_offset, f"undocumented offset fields: {missing_offset}"


def test_every_error_code_is_documented_with_its_exit_status() -> None:
    codes = _error_codes()
    rows = _table_rows(_section("Errors and exit status"))

    assert codes, "no CliError codes found in redact_files.py"
    missing = set(codes) - set(rows)
    assert not missing, f"undocumented error codes: {missing}"
    documented = {code: int(rows[code][0]) for code in codes}
    assert documented == codes


def test_example_report_matches_the_report_shape() -> None:
    match = re.search(r"```json\n(.*?)```", _section("Report fields"), re.DOTALL)
    assert match, "guide has no example report"
    example = json.loads(match[1])
    sample = _sample_summary()

    assert example.keys() == sample.keys()
    assert example["total_spans"] == len(example["offsets"])
    assert sum(example["per_label_counts"].values()) == example["total_spans"]
    for offset in example["offsets"]:
        assert offset.keys() == sample["offsets"][0].keys()


def test_every_format_value_is_documented() -> None:
    section = _section("Line-delimited files")
    missing = {
        name for name in redact_files._FORMAT_ALIASES if f"`{name}`" not in section
    }
    assert not missing, f"undocumented --format values: {missing}"
