"""Smoke tests for examples/comparator_matrix_custom_runner.py."""

from __future__ import annotations

from examples.comparator_matrix_custom_runner import main
from openmed.eval import STATUS_SCORED


def test_comparator_matrix_custom_runner_example(capsys) -> None:
    payload = main()
    captured = capsys.readouterr().out

    rows = {row["system"]: row for row in payload["rows"]}
    assert list(rows) == ["OpenMed", "regex-baseline"]
    assert rows["OpenMed"]["status"] == STATUS_SCORED
    assert rows["regex-baseline"]["status"] == STATUS_SCORED
    assert rows["OpenMed"]["leakage_rate"] == 0.0
    assert rows["regex-baseline"]["leakage_rate"] > 0.0
    assert "| `OpenMed` | scored |" in captured
    assert "| `regex-baseline` | scored |" in captured
