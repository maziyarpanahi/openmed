"""Runnable offline example comparing OpenMed with a custom regex runner."""

from __future__ import annotations

import re
from typing import Any

from openmed.eval import ComparatorAdapter, run_comparator_matrix
from openmed.eval.harness import BenchmarkFixture

_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _synthetic_fixtures() -> list[BenchmarkFixture]:
    """Return small invented clinical-style fixtures for offline evaluation."""
    return [
        BenchmarkFixture.from_mapping(
            {
                "id": "synthetic-01",
                "text": "Patient Alex Rivera visited on 2026-04-12.",
                "language": "en",
                "gold_spans": [
                    {"start": 8, "end": 19, "label": "PERSON"},
                    {"start": 31, "end": 41, "label": "DATE"},
                ],
            }
        ),
        BenchmarkFixture.from_mapping(
            {
                "id": "synthetic-02",
                "text": "Contact Jordan Lee regarding lab date 2026-05-03.",
                "language": "en",
                "gold_spans": [
                    {"start": 8, "end": 18, "label": "PERSON"},
                    {"start": 38, "end": 48, "label": "DATE"},
                ],
            }
        ),
        BenchmarkFixture.from_mapping(
            {
                "id": "synthetic-03",
                "text": "Follow-up for Samira Patel scheduled on 2026-06-19.",
                "language": "en",
                "gold_spans": [
                    {"start": 14, "end": 26, "label": "PERSON"},
                    {"start": 40, "end": 50, "label": "DATE"},
                ],
            }
        ),
    ]


def _deterministic_openmed_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    """Deterministic offline runner standing in for OpenMed predictions."""
    del model_name, device
    return fixture.gold_spans


def _regex_baseline_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> list[dict[str, Any]]:
    """Simple regex baseline that catches ISO dates but misses person names."""
    del model_name, device
    return [
        {
            "start": match.start(),
            "end": match.end(),
            "label": "DATE",
            "text": match.group(0),
        }
        for match in _DATE_RE.finditer(fixture.text)
    ]


def main() -> dict[str, Any]:
    """Run the comparator matrix offline, print its Markdown table, and return it."""
    report = run_comparator_matrix(
        _synthetic_fixtures(),
        adapters=[
            ComparatorAdapter(name="regex-baseline", runner=_regex_baseline_runner),
        ],
        suite_name="synthetic-custom-runner",
        openmed_runner=_deterministic_openmed_runner,
        generated_at="2026-07-01T00:00:00Z",
    )
    print(report.to_markdown())
    return report.to_dict()


if __name__ == "__main__":
    main()
